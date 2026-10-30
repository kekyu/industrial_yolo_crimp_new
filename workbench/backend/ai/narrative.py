# -*- coding: utf-8 -*-
"""把指标渲染成中文诊断报告 —— **数值只读的结构保证在这里**。

规矩只有一条：**正文里任何含数字的行，都必须从 ``Locked.add`` 出去。**
``add`` 一边格式化、一边把这句原文登记进 segments，而 segments 正是
guard 白名单的唯一来源。于是"每个数字都能指回程序写下的某句话"是**结构上
成立**的，不靠事后补救；漏登记一句，guard 立刻报错。

模型写的那几段（成因/建议）走 ``prose``，进 ``>`` 引用块。它们不含数字是
接口层的责任，narrative 不再断言一遍——因为引用块里允许出现样本名，
而样本名是含数字的。

报告的形态对着需求里那份草图来：检测结论 → 超标项 → 其他检测结果 → 成因建议。
"""
import statistics

from workbench.backend.ai import guard
from workbench.backend.ai import metrics
from workbench.backend.ai.evidence import KNOWLEDGE

# 报告里的批次漂移阈值，与判定卡 E2 的 AW 阈值（judgment.DRIFT_DEG）保持一致。
DRIFT_AW_DEG = 2.0

# 模型没被调用时，正文里不能出现原因码（"http_500" 里的 500 是数字）。
# 所以这里把原因码翻成不含数字的中文短语，原始 code 只进 ai_report.json。
REASON_TEXT = {
    "no_api_key": "未配置接口密钥",
    "no_llm": "命令行指定不使用模型",
    "network": "网络不可达",
    "timeout": "接口调用超时",
    "bad_json": "模型回包无法解析",
    "not_object": "模型回包结构不对",
    "missing_field": "模型回包缺字段",
    "extra_field": "模型回包多出字段",
    "bad_type": "模型回包字段类型不对",
    "too_long": "模型回包超长",
    "digits_in_prose": "模型回包含数字，已整份丢弃",
    "bad_response_json": "接口返回的不是 JSON",
    "bad_response_shape": "接口返回结构不对",
}
_UNKNOWN_REASON = "接口不可用"

VERDICT_TEXT = {metrics.PASS: "Pass", metrics.FAIL: "Fail", metrics.UNKNOWN: "未判定"}

_FALLBACK_CAUSE = (
    "未调用语言模型，这里给出通用提示：压接尺寸偏离通常与钳口磨损、压力设定、"
    "端子来料批次、线径与绞合结构差异有关，也可能来自截面制样与装夹角度。"
    "具体成因需结合工艺记录人工复核。"
)
_FALLBACK_ADVICE = [
    "优先复检判定未通过的试样，确认测量与判定无误。",
    "核对压接钳口状态与压力设定，并检查端子来料批次。",
    "按型号分档补充限值规格后重跑判定。",
]


class Locked:
    """报告正文的装配台。数字的唯一出口。"""

    def __init__(self, names=()):
        self.names = list(names)
        self.segments = []
        self.lines = []

    # ---- 三种写法 ----

    def add(self, template, *args):
        """含数字的行必须走这里：格式化 → 登记进 segments → 追加到正文。"""
        text = template % args if args else template
        self.segments.append(text)
        self.lines.append(text)
        return text

    def raw(self, text=""):
        """不含数字的原文（标题、标签、表头、说明）。含数字会当场报错。"""
        guard.assert_digit_free(text)
        self.lines.append(text)
        return text

    def blank(self):
        self.lines.append("")

    def prose(self, text):
        """模型写的段落，逐行放进引用块。空文本写不出任何行。"""
        written = []
        for line in str(text).splitlines():
            if line.strip():
                written.append("> %s" % line.strip())
        self.lines.extend(written)
        return written

    def markdown(self):
        return "\n".join(self.lines) + "\n"


def counts(samples):
    """批次计数。指标项数、其中有多少具备判定依据、多少项未通过。"""
    result = {"samples": len(samples), "measured": 0, "unmeasured": 0,
              "metrics": 0, "judged": 0, "failed": 0, "failed_samples": 0}
    for sample in samples:
        if sample["metrics"]:
            result["measured"] += 1
        else:
            result["unmeasured"] += 1
            continue
        hit = False
        for metric in sample["metrics"]:
            result["metrics"] += 1
            if metric["pass"] != metrics.UNKNOWN:
                result["judged"] += 1
            if metric["pass"] == metrics.FAIL:
                result["failed"] += 1
                hit = True
        if hit:
            result["failed_samples"] += 1
    return result


def _verdict_sentence(sample_name, metric):
    """超标项的一句话，形态对着需求里的草图。"""
    if metric["kind"] == "upper":
        bracket = "（上限 %s %s，超出 %s %s）" % (
            "%.2f" % metric["limit"], metric["unit"],
            "%.2f" % abs(metric["dev"]), metric["unit"])
    else:
        bracket = "（下限 %s %s，低于 %s %s）" % (
            "%.2f" % metric["limit"], metric["unit"],
            "%.2f" % abs(metric["dev"]), metric["unit"])
    return "`%s` 的 %s 测量值为 %s %s，判定为 Fail%s。" % (
        sample_name, metric["name"], metric["value"], metric["unit"], bracket)


def numbering(samples):
    """序号与 sheet.png / sheet_index.txt 对齐：按样本名排序，两位补零。"""
    order = sorted(range(len(samples)), key=lambda i: samples[i]["sample"])
    return {index: "#%02d" % (rank + 1) for rank, index in enumerate(order)}


def build_payload(samples, judgement, generated_at):
    """给模型看的数字摘要（拼进提示词的那份 JSON）。

    这里的数值**不进报告正文**——模型被要求一个数字都不许写，
    所以这些数字不必登记进 segments。

    数值一律用字符串：免得 ``226.36000000000001`` 这种浮点噪声跑进提示词，
    让模型误以为"这个数就是这么长"。
    """
    stat = counts(samples)
    applied = bool(judgement["applied"])

    buckets = {}
    for sample in samples:
        for metric in sample["metrics"]:
            bucket = buckets.setdefault(metric["name"],
                                        {"unit": metric["unit"], "values": []})
            try:
                bucket["values"].append(float(metric["value"]))
            except ValueError:
                continue

    summary = []
    for name, bucket in buckets.items():
        if not bucket["values"]:
            continue
        summary.append({
            "指标": name, "单位": bucket["unit"],
            "试样数": str(len(bucket["values"])),
            "中位": "%.2f" % statistics.median(bucket["values"]),
            "最小": "%.2f" % min(bucket["values"]),
            "最大": "%.2f" % max(bucket["values"]),
        })

    failed = []
    for sample in samples:
        for metric in sample["metrics"]:
            if metric["pass"] == metrics.FAIL and (applied or metric.get("rule")):
                failed.append({
                    "试样": sample["sample"], "指标": metric["name"],
                    "数值": metric["value"], "单位": metric["unit"],
                    "限值类型": "上限" if metric["kind"] == "upper" else "下限",
                    "限值": "%.2f" % metric["limit"],
                    "偏差": "%.2f" % metric["dev"],
                })

    broken = [{"试样": sample["sample"], "状态": sample["status"]}
              for sample in samples if not sample["metrics"]]

    return {
        "批次": {"生成时间": generated_at,
                 "参与判定的试样数": str(stat["measured"]),
                 "未参与判定的试样数": str(stat["unmeasured"]),
                 "指标项数": str(stat["metrics"]),
                 "未通过项数": str(stat["failed"]),
                 "涉及的试样数": str(stat["failed_samples"]),
                 "判定单位": judgement["unit"],
                 "是否已做判定": "是" if applied else "否"},
        "指标汇总": summary,
        "未通过清单": failed,
        "未参与判定的试样": broken,
    }


def _judged(metric, applied):
    """这一项有没有真的判过：限值整体生效，或它被硬规则（αw>30°）判过。"""
    return bool(applied or metric.get("rule"))


def _verdict(metric, applied):
    """判定没生效时，指标一律显示"未判定"。

    不能因为上游数据里躺着一个 fail 标记就报超标——判定必须真的算过。
    硬规则判过的指标（带 rule）即使限值整体不生效也显示真实判定。
    """
    if not _judged(metric, applied):
        return VERDICT_TEXT[metrics.UNKNOWN]
    return VERDICT_TEXT[metric["pass"]]


def _status_text(status):
    """试样测量状态的人话。ok 是唯一成功值，其余原样带上。"""
    if status == "ok":
        return "测量成功"
    return "测量失败（%s）" % (status or "未知原因")


def _basis_text(metric, applied):
    """这项是按什么判的：内置规则 / 规格限值 / 没判。"""
    if metric.get("rule"):
        return "αw 内置规则"
    if metric.get("pass") == metrics.UNKNOWN:
        return "未判定"
    if applied and metric.get("limit") is not None:
        return "限值（上限）" if metric.get("kind") == "upper" else "限值（下限）"
    return "—"


def render_batch(samples, judgement, generated_at, source, limits_source,
                 prose=None, llm_reason="", batch=None, params=None,
                 llm_info=None):
    """渲染整批报告，返回 (markdown, segments)。

    judgment 来自 metrics.apply_limits；prose 为 None 表示没调用模型。
    batch 为批次行（id/name/created_at），无则省略批次块；
    params 为该次生成的参数（模型/imgsz 等），无则打印"未记录"。
    """
    book = Locked([sample["sample"] for sample in samples])
    numbers = numbering(samples)
    stat = counts(samples)
    applied = bool(judgement["applied"])

    # ---- 抬头 ----
    book.raw("# 压接质量诊断报告")
    book.blank()
    book.add("- 生成时间：%s", generated_at)
    if batch:
        book.add("- 批次：%s %s（%d 个试样）",
                 batch.get("no") or "", batch.get("name") or "", len(samples))
        if batch.get("created_at"):
            book.add("- 批次时间：%s", batch["created_at"])
    book.add("- 数据来源：%s（%d 行）", source, len(samples))
    book.add("- 判定单位：%s", judgement["unit"])
    book.add("- 限值来源：%s", limits_source)
    if params:
        used = bool((llm_info or {}).get("used"))
        book.add("- 生成参数：判定型号 %s · 语言模型 %s",
                 params.get("article") or "未指定（全局限值）",
                 ("已使用（%s）" % (llm_info or {}).get("model", ""))
                 if used else "未使用")
    book.raw("- 说明：引用块（> 开头）里的文字由语言模型撰写；"
             "所有数字均由程序按上游输出写入，并经逐位一致校验。")
    book.blank()

    # ---- 一、检测结论 ----
    book.raw("## 一、检测结论")
    book.blank()
    review = (prose or {}).get("总体评述")
    if review:
        book.prose(review)
        book.blank()
    if applied:
        book.add("本次检测覆盖 %d 个试样、%d 项指标；其中 %d 项具备判定依据，"
                 "发现 %d 项未通过（涉及 %d 个试样）。",
                 stat["measured"], stat["metrics"], stat["judged"],
                 stat["failed"], stat["failed_samples"])
    else:
        book.add("本次检测覆盖 %d 个试样、%d 项指标；长度项本次不做合格判定。",
                 stat["measured"], stat["metrics"])
        if judgement["reason"] == "unit_mismatch":
            book.add("原因：限值单位是 %s，与本批测量单位 %s 不一致。",
                     judgement["limits_unit"], judgement["unit"])
        else:
            book.raw("原因：限值文件缺失或为空。本次只做描述性统计，"
                     "不能据此认为全部合格。")
        aw_rule = judgement.get("aw_rule") or {}
        if stat["judged"]:
            book.add("其中支撑角 αw 按内置规则（大于 %s° 判不合格）判定："
                     "%d 项未通过。", "%g" % aw_rule.get("threshold", 30.0),
                     aw_rule.get("failed", 0))
    book.blank()
    if applied:
        if stat["failed"]:
            book.add("- 批次结论：存在不合格（%d 项未通过，涉及 %d 个试样）。",
                     stat["failed"], stat["failed_samples"])
        else:
            book.raw("- 批次结论：合格（未发现未通过的指标项）。")
    else:
        book.raw("- 批次结论：未判定（本次没有可用的合格判定依据）。")
    book.blank()

    # ---- 二、试样一览（一行一个试样；PDF 版此处带缩略图） ----
    book.raw("## 二、试样一览")
    book.blank()
    for index, sample in enumerate(samples):
        if sample["metrics"]:
            book.add("- %s `%s` · %s · %d 项指标",
                     numbers[index], sample["sample"],
                     _status_text(sample["status"]), len(sample["metrics"]))
        else:
            book.add("- %s `%s` · %s · 未产生指标",
                     numbers[index], sample["sample"],
                     _status_text(sample["status"]))
    book.blank()

    # ---- 三、超标项 ----
    book.raw("## 三、超标项")
    book.blank()
    failed = [(i, sample, metric)
              for i, sample in enumerate(samples)
              for metric in sample["metrics"]
              if metric["pass"] == metrics.FAIL and _judged(metric, applied)]
    if not failed:
        if applied:
            book.raw("本次检测未发现未通过的指标项。")
        elif stat["judged"]:
            book.raw("支撑角规则判定项均未超标；长度项未做合格判定。")
        else:
            book.raw("本次未做合格判定，因此没有超标项。")
        book.blank()
    else:
        for index, sample, metric in failed:
            book.add("%s：%s", numbers[index], _verdict_sentence(sample["sample"], metric))
        book.blank()

    # ---- 四、其他检测结果 ----
    book.raw("## 四、其他检测结果")
    book.blank()
    book.raw("| 序号 | 试样 | 指标 | 数值 | 单位 | 判定 | 判定依据 |")
    book.raw("|---|---|---|---|---|---|---|")
    for index, sample in enumerate(samples):
        if not sample["metrics"]:
            continue
        for metric in sample["metrics"]:
            book.add("| %s | `%s` | %s | %s | %s | %s | %s |",
                     numbers[index], sample["sample"], metric["name"],
                     metric["value"], metric["unit"],
                     _verdict(metric, applied), _basis_text(metric, applied))
    book.blank()

    # ---- 五、成因建议 ----
    book.raw("## 五、成因建议")
    book.blank()
    book.raw("### 成因分析")
    book.blank()
    cause = (prose or {}).get("成因分析")
    if cause:
        book.prose(cause)
    else:
        book.raw(_FALLBACK_CAUSE)
        book.add("（本次未使用语言模型：%s。原始原因码见 %s。）",
                 REASON_TEXT.get(llm_reason, _UNKNOWN_REASON), "ai_report.json")
    book.blank()
    book.raw("### 建议")
    book.blank()
    advice = (prose or {}).get("建议")
    if advice:
        for item in advice:
            book.prose("- %s" % item)
    else:
        for item in _FALLBACK_ADVICE:
            book.raw("- %s" % item)
    book.blank()

    # ---- 六、未参与判定的试样（有才写） ----
    broken = [(i, sample) for i, sample in enumerate(samples)
              if not sample["metrics"]]
    if broken:
        book.raw("## 六、未参与判定的试样")
        book.blank()
        for index, sample in broken:
            book.add("%s：`%s` 测量失败（%s），未产生指标。",
                     numbers[index], sample["sample"], sample["status"])
        book.blank()

    # ---- 七、批次趋势与知识条款 ----
    book.raw("## 七、批次趋势与知识条款")
    book.blank()
    book.raw("### 批次趋势（历史序列）")
    book.blank()
    aw = []
    for index, sample in enumerate(samples):
        for metric in sample["metrics"]:
            if metric["name"] == "AW":
                try:
                    aw.append((numbers[index], float(metric["value"])))
                except ValueError:
                    continue
    aw.sort(key=lambda item: item[0])
    if len(aw) >= 2:
        delta = aw[-1][1] - aw[0][1]
        state = "漂移" if abs(delta) >= DRIFT_AW_DEG else "稳定"
        book.add("本批 %d 个试样含支撑角数据，αw 从 %s° 变到 %s°，"
                 "累计变化 %.2f°，阈值 %.2f°，判定：%s。",
                 len(aw), "%g" % aw[0][1], "%g" % aw[-1][1], delta,
                 DRIFT_AW_DEG, state)
    else:
        book.add("本批含支撑角数据的试样为 %d 个，样本不足两个，不判批次漂移。",
                 len(aw))
    book.blank()
    book.raw("### 工艺知识条款")
    book.blank()
    book.raw("以下条款仅用于解释，不参与合格判定。")
    book.blank()
    for item in KNOWLEDGE:
        book.add("- %s · %s：%s（来源：%s）",
                 item["id"], item["title"], item["text"], item["source"])
    book.blank()
    book.raw("---")
    book.raw("*本报告由压接质量工作台自动生成，用于辅助判定；"
             "最终结论以人工复核为准。*")
    book.blank()

    return book.markdown(), book.segments

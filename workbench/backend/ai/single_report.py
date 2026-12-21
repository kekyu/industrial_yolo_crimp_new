# -*- coding: utf-8 -*-
"""单图诊断报告：一条人工确认记录 → 一份独立诊断报告。

与批次报告（ai_report / narrative.render_batch）分开渲染，原因很直接：
单图报告的数据来源只有一张图，套用"批次结论 / 批次趋势"的写法会把
一份单图记录说成一批，数据来源就错了。

数值只读的规矩与批次报告一致：正文里含数字的行一律从 ``narrative.Locked``
出去，再由 ``guard`` 逐位校验。
"""
from datetime import datetime

from workbench.backend.ai import ai_config as config
from workbench.backend.ai import guard
from workbench.backend.ai import llm
from workbench.backend.ai import metrics
from workbench.backend.ai import narrative
from workbench.backend.ai import rulecard

SCHEMA = "crimp.single_report/1"

VERDICT_TEXT = {"pass": "Pass", "fail": "Fail", "unknown": "未判定"}
RESULT_TEXT = {"ok": "合格", "ng": "不合格"}


def _limits_path(article):
    return rulecard.limits_file_for(article) or config.LIMITS_PATH


def _limits_source_text(limits, limits_path):
    if limits is None:
        return "%s（不存在）" % limits_path.name
    if "示例值" in limits.get("note", ""):
        return "%s（随包示例值，不是真实规格）" % limits_path.name
    return limits_path.name


def _spec_text(block, unit):
    """限值块 → 一句规格要求。缺上限/下限时只写有的那一边。"""
    if not isinstance(block, dict):
        return "未配置限值"
    lower, upper = block.get("lower"), block.get("upper")
    suffix = unit or block.get("unit") or ""
    if lower is not None and upper is not None:
        return "%g ~ %g %s" % (float(lower), float(upper), suffix)
    if upper is not None:
        return "≤ %g %s" % (float(upper), suffix)
    if lower is not None:
        return "≥ %g %s" % (float(lower), suffix)
    return "未配置限值"


def _verdict(metric, applied):
    """与批次报告同口径：判定没生效时显示"未判定"，硬规则判过的除外。"""
    if not (applied or metric.get("rule")):
        return VERDICT_TEXT["unknown"]
    return VERDICT_TEXT.get(metric.get("pass"), "未判定")


def _failed_items(sample, applied):
    items = []
    for metric in sample["metrics"]:
        if metric["pass"] != metrics.FAIL or not (applied or metric.get("rule")):
            continue
        items.append({"name": metric["name"], "value": metric["value"],
                      "unit": metric["unit"], "kind": metric.get("kind"),
                      "limit": metric.get("limit"), "dev": metric.get("dev")})
    return items


def _render(sample, record, judgement, limits, limits_source, generated_at,
            prose=None, llm_reason="", llm_info=None):
    """拼正文。返回 (markdown, segments)。"""
    book = narrative.Locked([sample["sample"]])
    applied = bool(judgement["applied"])
    metrics_rows = sample["metrics"]
    judged = sum(1 for metric in metrics_rows
                 if metric["pass"] != metrics.UNKNOWN)
    failed = _failed_items(sample, applied)

    # ---- 抬头 ----
    book.raw("# 单图诊断报告")
    book.blank()
    book.add("- 生成时间：%s", generated_at)
    book.add("- 判定单位：%s", judgement["unit"])
    book.add("- 限值来源：%s", limits_source)
    book.raw("- 说明：引用块（> 开头）里的文字由语言模型撰写；"
             "所有数字均由程序按检测记录写入，并经逐位一致校验。")
    book.blank()

    # ---- 一、图片信息 ----
    book.raw("## 一、图片信息")
    book.blank()
    book.add("- 检测记录：#%d", int(record["id"]))
    book.add("- 检测时间：%s", record.get("created_at") or "未记录")
    book.add("- 端子型号：%s", record.get("article") or "未指定（全局限值）")
    book.add("- 图片文件：%s", record.get("image_name") or "未保存原图")
    book.add("- 人工最终判定：%s", RESULT_TEXT.get(record.get("human_result"),
                                                   "未判定"))
    book.add("- 算法判定：%s", RESULT_TEXT.get(record.get("algorithm_result"),
                                              "未判定"))
    if (record.get("algorithm_result") in ("ok", "ng")
            and record.get("human_result") in ("ok", "ng")
            and record["algorithm_result"] != record["human_result"]):
        book.raw("- 说明：算法判定与人工判定不一致，已作为误判样本留档。")
    book.blank()

    # ---- 二、检测指标与规格限值对比 ----
    book.raw("## 二、检测指标与规格限值对比")
    book.blank()
    book.add("本图共测得 %d 项指标，其中 %d 项具备判定依据，%d 项未通过。",
             len(metrics_rows), judged, len(failed))
    book.blank()
    book.raw("| 指标 | 数值 | 单位 | 规格要求 | 判定 |")
    book.raw("|---|---|---|---|---|")
    limit_map = (limits or {}).get("default") or {}
    for metric in metrics_rows:
        block = limit_map.get(metric["name"])
        book.add("| %s | %s | %s | %s | %s |", metric["name"], metric["value"],
                 metric["unit"], _spec_text(block, metric["unit"]),
                 _verdict(metric, applied))
    book.blank()
    if not applied:
        if judgement["reason"] == "unit_mismatch":
            book.add("原因：限值单位是 %s，与本次测量单位 %s 不一致，"
                     "长度项未做合格判定。",
                     judgement["limits_unit"], judgement["unit"])
        else:
            book.raw("原因：限值文件缺失或为空。本次只做描述性展示，"
                     "不能据此认为合格。")
        book.blank()

    # ---- 三、异常项目 ----
    book.raw("## 三、异常项目")
    book.blank()
    if not failed:
        if applied:
            book.raw("本图未发现未通过的指标项。")
        else:
            book.raw("本次未做合格判定，因此没有超标项。")
        book.blank()
    else:
        for item in failed:
            kind = "上限" if item.get("kind") == "upper" else "下限"
            book.add("`%s` 的 %s 测量值为 %s %s，%s %s %s，判定为不合格"
                     "（偏差 %s %s）。",
                     sample["sample"], item["name"], item["value"],
                     item["unit"], kind, "%g" % item["limit"], item["unit"],
                     "%g" % abs(item["dev"]), item["unit"])
        book.blank()

    # ---- 四、AI 诊断建议 ----
    book.raw("## 四、AI 诊断建议")
    book.blank()
    book.raw("### 总体评述")
    book.blank()
    review = (prose or {}).get("总体评述")
    if review:
        book.prose(review)
    else:
        book.raw("本次未使用语言模型，这里给出通用提示：单图结论仅代表这一张"
                 "截面，工艺判断需结合同批次其他样本与现场记录。")
    book.blank()
    book.raw("### 成因分析")
    book.blank()
    cause = (prose or {}).get("成因分析")
    if cause:
        book.prose(cause)
    else:
        book.raw(narrative._FALLBACK_CAUSE)
        book.add("（本次未使用语言模型：%s。原始原因码见报告结构化数据。）",
                 narrative.REASON_TEXT.get(llm_reason,
                                           narrative._UNKNOWN_REASON))
    book.blank()
    book.raw("### 建议")
    book.blank()
    advice = (prose or {}).get("建议")
    if advice:
        for item in advice:
            book.prose("- %s" % item)
    else:
        for item in narrative._FALLBACK_ADVICE:
            book.raw("- %s" % item)
    book.blank()

    # ---- 五、工艺知识条款 ----
    book.raw("## 五、工艺知识条款")
    book.blank()
    book.raw("以下条款仅用于解释，不参与合格判定。")
    book.blank()
    for item in narrative.KNOWLEDGE:
        book.add("- %s · %s：%s（来源：%s）",
                 item["id"], item["title"], item["text"], item["source"])
    book.blank()
    book.raw("---")
    book.raw("*本报告由压接质量工作台按单图检测记录自动生成，用于辅助判定；"
             "最终结论以人工复核为准。*")
    book.blank()
    return book.markdown(), book.segments


def run(record, measures, generated_at=None, use_llm=True, ask=None):
    """生成一份单图报告，返回 {artifact, markdown, segments}。

    record 是已整理好的记录信息（id/created_at/article/image_name/
    human_result/algorithm_result）；measures 是 detection_records
    measures_json 里的原始行，判定在这里重新按型号限值做一遍。
    """
    generated_at = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M")
    sample = metrics.from_measures(measures, "记录%d" % int(record["id"]),
                                   status="ok")
    if not sample["metrics"]:
        raise ValueError("该记录没有可用的测量数据，无法生成报告")
    limits_path = _limits_path(record.get("article") or "")
    limits = metrics.load_limits(limits_path)
    unit = metrics.unit_of([sample])
    judgement = metrics.apply_limits([sample], limits, unit)
    limits_source = _limits_source_text(limits, limits_path)

    llm_info = {"used": False, "model": config.LLM_MODEL, "attempts": 0,
                "reason": "no_llm"}
    prose = None
    if use_llm:
        payload = narrative.build_payload([sample], judgement, generated_at)
        asker = ask or llm.ask
        try:
            answer = asker(payload, names=[sample["sample"]])
        except llm.LLMError as exc:
            llm_info.update({"reason": exc.reason})
        except Exception as exc:                       # noqa: BLE001 - 兜底降级
            llm_info.update({"reason": "unexpected", "detail": str(exc)[:200]})
        else:
            prose = answer["prose"]
            llm_info.update({"used": True, "model": answer.get("model", ""),
                             "attempts": answer.get("attempts", 1)})

    markdown, segments = _render(sample, record, judgement, limits,
                                 limits_source, generated_at, prose=prose,
                                 llm_reason=llm_info["reason"],
                                 llm_info=llm_info)
    guard_report = guard.check(markdown, segments, [sample["sample"]])
    if not guard_report["ok"] and prose is not None:
        # 模型散文里混进了数字：整份退回纯模板，理由如实记下
        llm_info.update({"used": False, "reason": "digits_in_prose"})
        markdown, segments = _render(sample, record, judgement, limits,
                                     limits_source, generated_at, prose=None,
                                     llm_reason=llm_info["reason"],
                                     llm_info=llm_info)
        guard_report = guard.check(markdown, segments, [sample["sample"]])
    guard.assert_numbers(markdown, segments, [sample["sample"]])

    artifact = {
        "schema": SCHEMA,
        "kind": "single",
        "generated_at": generated_at,
        "record": dict(record),
        "unit": judgement["unit"],
        "limits": {"source": limits_source,
                   "applied": judgement["applied"],
                   "unit": judgement["limits_unit"],
                   "reason": judgement["reason"]},
        "sample": sample,
        "failed": _failed_items(sample, judgement["applied"]),
        "llm": dict(llm_info),
        "guard": guard_report,
    }
    return {"artifact": artifact, "markdown": markdown, "segments": segments}

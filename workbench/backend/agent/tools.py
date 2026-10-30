# -*- coding: utf-8 -*-
"""助手能调的工具 —— 八个函数，进出都是普通字典，**没有一个碰网络**。

前七个只读，只有 ``generate_report`` 有副作用（出报告并入库）。

这一层是"回答里的数字只读"的**生产端**：

- 工具返回里任何带数字的字符串，都要先过 ``Ledger.wrap`` 换成一个占位符
  ``[[#7]]``。数值的真值只留在 ledger 里，等 answer.py 替换时写进回答。
  于是模型手里只有句式和占位符，一个数字都碰不到——它想编也编不出来。
- **样本名是唯一的例外**：名字本身就是数字串（``1.27.908638母1   5#``）。
  把名字也换成占位符，等于"名字里的数字随便写"，guard 那道防线会漏；
  所以名字原样返回，由 guard 按整段掩码处理。
- 也**不把库里的整段原文原样递给模型**（比如报告正文）。要给的字段都由这里
  拼出来，拼的时候数字已经是占位符了。报告全文走页面上的下载按钮，不经过模型。

``call`` 是给模型用的入口：认名字、转参数、把异常翻成一句人话回给模型。
"""
import json
import re
import statistics
from pathlib import Path

from workbench.backend.ai import ai_report
from workbench.backend.ai import ai_config as config
from workbench.backend.ai import guard
from workbench.backend.ai import metrics
from workbench.backend.ai import narrative
from workbench.backend.agent import ingest

# 比较符：模型嘴里的写法 → store 认的那几个。全角 ≥ ≤ 也收，
# 省得它换个写法就报错。（能拼进 SQL 的只有 store.OP_SQL 里的那张表，这里是翻译。）
OPS = {">": ">", ">=": ">=", "<": "<", "<=": "<=", "=": "=", "==": "=",
       "≥": ">=", "≤": "<=", "＞": ">", "＜": "<"}

YES, NO = "是", "否"
DEFAULT_FIND_LIMIT = 50          # 一次最多列多少行，免得把提示词撑爆

# 出报告时把库里的限值快照落到这个文件上，让报告的判定依据和库里同源
SNAPSHOT_NAME = "limits.snapshot.json"

_TOKEN_RE = re.compile(r"\[\[(#[0-9]+)\]\]")


class ToolError(Exception):
    """参数不对、查不到东西。上层把这句话原样回给模型，让它自己改。"""


# ---------------------------------------------------------------- 登记簿


class Ledger:
    """给模型看的数字登记簿：每个数值换成一个占位符 ``[[#N]]``。"""

    def __init__(self, names=()):
        self.names = list(names)
        self._name_set = set(self.names)
        self.entries = []
        self.adopted = []

    def add(self, value, unit="", source=""):
        """登记一个数值，返回它的占位符。"""
        index = len(self.entries) + 1
        self.entries.append({"key": "#%d" % index, "value": str(value),
                             "unit": unit, "from": source})
        return "[[#%d]]" % index

    def number(self, value, unit="", source=""):
        """明确的数值（计数、中位数、偏差）：多短都换成占位符。"""
        return self.add(value, unit, source)

    def wrap(self, value, unit="", source=""):
        """带数字的字符串 → 占位符；其余原样返回。"""
        text = "" if value is None else str(value)
        if text in self._name_set or not guard.contains_digits(text):
            return text
        return self.add(text, unit, source)

    def adopt(self, text):
        """把上一轮**已通过校验**的回答里的数字收进白名单。"""
        self.adopted.extend(guard.contains_digits(text))

    def segments(self):
        """给 guard 的白名单：登记过的每个数值原文 + 采纳的历史数字。"""
        return [entry["value"] for entry in self.entries] + list(self.adopted)

    def as_dict(self):
        """给界面还原用的对照表：``#1`` → 真值 + 单位 + 出处。"""
        return {entry["key"]: {"value": entry["value"], "unit": entry["unit"],
                               "from": entry["from"]} for entry in self.entries}


def resolve(payload, ledger):
    """把 payload 里的 ``[[#N]]`` 还原成数值 —— 给界面显示用，不参与校验。"""
    if hasattr(ledger, "as_dict"):
        ledger = ledger.as_dict()
    if isinstance(payload, dict):
        return {key: resolve(value, ledger) for key, value in payload.items()}
    if isinstance(payload, list):
        return [resolve(item, ledger) for item in payload]
    if isinstance(payload, str):
        return _TOKEN_RE.sub(
            lambda match: ledger.get(match.group(1), {}).get("value", match.group(0)),
            payload)
    return payload


# ---------------------------------------------------------------- 内部零件


def _result(name, args, data, book, names=(), note=""):
    return {"tool": name, "args": args, "data": data,
            "ledger": book.as_dict(), "names": sorted(set(names)), "note": note}


def batch_of(db, batch):
    """批次参数：可以是 id、批次名，或者 None（默认最近导入的那一批）。"""
    if batch is None:
        batches = db.list_batches()
        if not batches:
            raise ToolError("库里还没有数据，先在页面上点「导入本批数据」。")
        return batches[0]
    text = str(batch).strip()
    found = db.get_batch(int(text)) if text.isdigit() else db.find_batch(text)
    if found is None:
        raise ToolError("找不到批次 %r。可以先调 list_batches 看看有哪些批次。"
                        % (batch,))
    return found


def _previous_of(db, batch):
    """上一批：id 比这批小的里面最新的那一批。"""
    earlier = [row for row in db.list_batches() if row["id"] < batch["id"]]
    if not earlier:
        raise ToolError("批次 %r 之前没有别的批次，没法对比。" % (batch["name"],))
    return earlier[0]


def _samples_of(db, batch_id):
    """库里的样本 → narrative/metrics 认识的形状（库里叫 name，那边叫 sample）。"""
    return [{"sample": row["name"], "status": row["status"],
             "metrics": row["metrics"]} for row in db.list_samples(batch_id)]


def _judgement_of(db, batch):
    """判定的口径。**不重新判**，从库里已有的 pass 反推。"""
    samples = _samples_of(db, batch["id"])
    applied = any(metric["pass"] != metrics.UNKNOWN
                  for sample in samples for metric in sample["metrics"])
    limits = db.get_limits(batch["limits_id"]) if batch["limits_id"] else None
    return {"configured": limits is not None, "applied": applied,
            "unit": batch["unit"], "limits_unit": (limits or {}).get("unit"),
            "reason": "" if applied else "not_configured"}


def _limits_note(book, limits):
    """限值来源的一句话。文件名不带数字，示例值必须自报家门。"""
    if limits is None:
        return "未配置（这批没做合格判定）"
    label = limits["name"]
    if limits["is_example"]:
        label += "（随包示例值，不是真实规格）"
    return label


def _verdict_word(pass_value):
    return narrative.VERDICT_TEXT.get(pass_value, "未判定")


def _metric_cells(book, metric, source):
    """一个指标的公共格子：数值走占位符，限值和偏差按报告的写法两位小数。"""
    cells = {"指标": metric["name"], "数值": book.wrap(metric["value"], source=source),
             "单位": metric["unit"], "判定": _verdict_word(metric["pass"])}
    if metric.get("limit") is not None:
        cells["限值类型"] = "上限" if metric.get("kind") == "upper" else "下限"
        cells["限值"] = book.number("%.2f" % metric["limit"], source=source + ".limit")
    if metric.get("dev") is not None:
        cells["偏差"] = book.number("%.2f" % metric["dev"], source=source + ".dev")
    return cells


def _numbering(samples):
    """样本名 → 序号 #NN，与报告和总览图对齐。"""
    numbers = narrative.numbering(samples)
    return {sample["sample"]: numbers[index]
            for index, sample in enumerate(samples)}


def _per_metric(samples):
    """每个指标的中位/最小/最大/未通过项数。"""
    buckets = {}
    for sample in samples:
        for metric in sample["metrics"]:
            bucket = buckets.setdefault(metric["name"], {
                "unit": metric["unit"], "values": [], "failed": 0})
            if metric["pass"] == metrics.FAIL:
                bucket["failed"] += 1
            try:
                bucket["values"].append(float(metric["value"]))
            except ValueError:
                continue
    summary = {}
    for name, bucket in buckets.items():
        if not bucket["values"]:
            continue
        summary[name] = {
            "unit": bucket["unit"],
            "count": len(bucket["values"]),
            "median": "%.2f" % statistics.median(bucket["values"]),
            "min": "%.2f" % min(bucket["values"]),
            "max": "%.2f" % max(bucket["values"]),
            "failed": bucket["failed"],
        }
    return summary


def _find_sample(db, batch_id, name):
    """按名字找样本。精确找不到，就再比一轮"把连续空白折叠掉"的名字。"""
    sample = db.find_sample(batch_id, name)
    if sample is not None:
        return sample
    want = " ".join(str(name).split())
    for row in db.list_samples(batch_id):
        if " ".join(row["name"].split()) == want:
            return row
    return None


# ---------------------------------------------------------------- 八个工具


def list_batches(db, book=None):
    """有哪些批次。不知道批次 id 时先调这个。"""
    book = book or Ledger()
    counts = db.sample_counts()
    rows = []
    for batch in db.list_batches():
        limits = db.get_limits(batch["limits_id"]) if batch["limits_id"] else None
        rows.append({"批次id": batch["id"],
                     "批次名": book.wrap(batch["name"], source="batch.name"),
                     "导入时间": book.wrap(batch["created_at"], source="batch.time"),
                     "样本数": book.number(counts.get(batch["id"], 0),
                                          source="sample_counts"),
                     "单位": batch["unit"],
                     "限值": _limits_note(book, limits)})
    return _result("list_batches", {}, {"批次数": book.number(len(rows),
                                                             source="batch_count"),
                                        "批次": rows}, book)


def batch_summary(db, batch=None, book=None):
    """某批的计数 + 每个指标的中位/极值/未通过项数。问"这批怎么样"先用它。"""
    book = book or Ledger()
    row = batch_of(db, batch)
    samples = _samples_of(db, row["id"])
    stat = narrative.counts(samples)
    spread = _per_metric(samples)
    limits = db.get_limits(row["limits_id"]) if row["limits_id"] else None

    data = {"批次id": row["id"],
            "批次名": book.wrap(row["name"], source="batch.name"),
            "单位": row["unit"],
            "限值": _limits_note(book, limits),
            "样本数": book.number(stat["samples"], source="counts.samples"),
            "测出指标的样本数": book.number(stat["measured"], source="counts.measured"),
            "未测出指标的样本数": book.number(stat["unmeasured"],
                                              source="counts.unmeasured"),
            "指标项数": book.number(stat["metrics"], source="counts.metrics"),
            "有判定依据的项数": book.number(stat["judged"], source="counts.judged"),
            "未通过项数": book.number(stat["failed"], source="counts.failed"),
            "涉及样本数": book.number(stat["failed_samples"],
                                      source="counts.failed_samples"),
            "指标汇总": [
                {"指标": name, "单位": item["unit"],
                 "试样数": book.number(item["count"], source="spread.%s" % name),
                 "中位": book.number(item["median"], source="spread.%s" % name),
                 "最小": book.number(item["min"], source="spread.%s" % name),
                 "最大": book.number(item["max"], source="spread.%s" % name),
                 "未通过项数": book.number(item["failed"], source="spread.%s" % name)}
                for name, item in spread.items()]}
    if not stat["judged"]:
        data["判定说明"] = "这批没有限值依据，只做描述性统计，不能当成全部合格。"
    return _result("batch_summary", {"batch": row["id"]}, data, book,
                   names=[sample["sample"] for sample in samples])


def failed_samples(db, batch=None, book=None):
    """超标清单：哪个试样、哪个指标、测了多少、限值多少、超了多少。"""
    book = book or Ledger()
    row = batch_of(db, batch)
    samples = _samples_of(db, row["id"])
    judgement = _judgement_of(db, row)
    numbers = _numbering(samples)

    rows = []
    if judgement["applied"]:
        for sample in samples:
            for metric in sample["metrics"]:
                if metric["pass"] != metrics.FAIL:
                    continue
                cells = {"序号": book.wrap(numbers[sample["sample"]],
                                          source="failed.no"),
                         "试样": sample["sample"]}
                cells.update(_metric_cells(book, metric, "failed.%s.%s"
                                           % (sample["sample"], metric["name"])))
                rows.append(cells)

    data = {"批次id": row["id"],
            "批次名": book.wrap(row["name"], source="batch.name"),
            "未通过项数": book.number(len(rows), source="failed.count"),
            "涉及样本数": book.number(len({cell["试样"] for cell in rows}),
                                     source="failed.samples"),
            "清单": rows}
    if not judgement["applied"]:
        data["判定说明"] = "这批没有限值依据，没做合格判定，所以没有超标项。"
    return _result("failed_samples", {"batch": row["id"]}, data, book,
                   names=[sample["sample"] for sample in samples])


def find_samples(db, batch=None, metric=None, op=None, value=None,
                 limit=DEFAULT_FIND_LIMIT, book=None):
    """按数值条件找样本，比如「CWM 大于 500 的」。op 收 > >= < <= =。"""
    book = book or Ledger()
    row = batch_of(db, batch)
    known = db.metric_names(row["id"])
    name = str(metric or "").strip()
    if name not in known:
        raise ToolError("这批没有 %r 这个指标，有的是：%s" % (metric, "、".join(known)))

    operator = OPS.get(str(op or "").strip())
    if operator is None:
        raise ToolError("比较符 %r 不认识，只能用 > >= < <= = 这几个。" % (op,))
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        raise ToolError("阈值 %r 不是数字。" % (value,))

    total, rows = db.find_metrics(row["id"], name, operator, threshold,
                                 limit=int(limit))
    listed = []
    for item in rows:
        cells = {"序号": book.wrap(item["no"], source="find.no"),
                 "试样": item["sample"], "指标": item["name"],
                 "数值": book.wrap(item["value"], source="find.%s" % item["sample"]),
                 "单位": item["unit"], "判定": _verdict_word(item["pass"])}
        if item["limit"] is not None:
            cells["限值类型"] = "上限" if item["kind"] == "upper" else "下限"
            cells["限值"] = book.number("%.2f" % item["limit"], source="find.limit")
        if item["dev"] is not None:
            cells["偏差"] = book.number("%.2f" % item["dev"], source="find.dev")
        listed.append(cells)

    rule = "%s %s" % (name, operator)
    data = {"批次id": row["id"],
            "批次名": book.wrap(row["name"], source="batch.name"),
            "条件": "%s %s" % (rule, book.number(_threshold_text(threshold),
                                                 unit=row["unit"],
                                                 source="find.threshold")),
            "符合条件的项数": book.number(total, source="find.total"),
            "列出的项数": book.number(len(listed), source="find.listed"),
            "清单": listed}
    if total > len(listed):
        data["提示"] = "符合条件的项比列出来的多，这里是按数值从大到小取的前几项。"
    return _result("find_samples", {"batch": row["id"], "metric": name,
                                    "op": operator, "value": threshold},
                   data, book, names=[item["sample"] for item in rows])


def _threshold_text(value):
    """阈值回显：整数就不带小数点，免得把 500 写成 500.00。"""
    return "%d" % value if float(value).is_integer() else "%g" % value


def sample_detail(db, batch=None, name=None, book=None):
    """某个试样的全部指标，以及它有没有核对图。"""
    book = book or Ledger()
    row = batch_of(db, batch)
    found = _find_sample(db, row["id"], str(name or "").strip())
    if found is None:
        raise ToolError("这批里找不到试样 %r。可以先调 batch_summary 或 "
                        "failed_samples 看有哪些试样。" % (name,))
    overlay = Path(found["overlay_path"]) if found["overlay_path"] else None
    data = {"批次id": row["id"],
            "批次名": book.wrap(row["name"], source="batch.name"),
            "序号": book.wrap(found["no"], source="detail.no"),
            "试样": found["name"],
            "状态": found["status"],
            "核对图": YES if (overlay and overlay.is_file()) else NO,
            "指标": [_metric_cells(book, metric, "detail.%s" % metric["name"])
                     for metric in found["metrics"]]}
    if not found["metrics"]:
        data["说明"] = "这个试样测量失败，没有产生指标。"
    return _result("sample_detail", {"batch": row["id"], "name": found["name"]},
                   data, book, names=[found["name"]])


def compare_batches(db, batch=None, against=None, book=None):
    """两批对比：每个指标的中位数差、未通过项数差。against 空着就是上一批。"""
    book = book or Ledger()
    one = batch_of(db, batch)
    other = batch_of(db, against) if against is not None else _previous_of(db, one)

    left = _samples_of(db, one["id"])
    right = _samples_of(db, other["id"])
    left_spread = _per_metric(left)
    right_spread = _per_metric(right)

    rows = []
    for name in left_spread:
        if name not in right_spread:
            continue
        item, other_item = left_spread[name], right_spread[name]
        rows.append({
            "指标": name, "单位": item["unit"],
            "中位A": book.number(item["median"], source="compare.%s" % name),
            "中位B": book.number(other_item["median"], source="compare.%s" % name),
            "中位差": book.number("%.2f" % (float(other_item["median"])
                                           - float(item["median"])),
                                 source="compare.%s" % name),
            "未通过项数A": book.number(item["failed"], source="compare.%s" % name),
            "未通过项数B": book.number(other_item["failed"], source="compare.%s" % name)})

    only_one = [name for name in left_spread if name not in right_spread]
    only_other = [name for name in right_spread if name not in left_spread]
    data = {"批次A": {"id": one["id"], "批次名": book.wrap(one["name"],
                                                          source="batch.name"),
                     "样本数": book.number(len(left), source="compare.samples")},
            "批次B": {"id": other["id"], "批次名": book.wrap(other["name"],
                                                            source="batch.name"),
                     "样本数": book.number(len(right), source="compare.samples")},
            "说明": "A 是后一批，B 是前一批；差 = B 减 A，正数表示 B 比 A 大。",
            "对比": rows}
    if only_one or only_other:
        data["只在一批里出现的指标"] = {
            "只在A里": only_one, "只在B里": only_other}
    return _result("compare_batches", {"batch": one["id"], "against": other["id"]},
                   data, book)


def get_report(db, batch=None, book=None):
    """这批最近那份诊断报告的情况。**只给结构化摘要，不给正文**。"""
    book = book or Ledger()
    row = batch_of(db, batch)
    report = db.latest_report(row["id"])
    data = {"批次id": row["id"], "批次名": book.wrap(row["name"], source="batch.name")}
    if report is None:
        data["有报告"] = NO
        data["说明"] = "这批还没有诊断报告，在页面上点「一键出诊断报告」即可。"
        return _result("get_report", {"batch": row["id"]}, data, book)

    headings = [line.strip("# ").strip() for line in report["markdown"].splitlines()
                if line.startswith("## ")]
    data.update({
        "有报告": YES,
        "报告id": report["id"],
        "生成时间": book.wrap(report["created_at"], source="report.created_at"),
        "用了模型": YES if report["llm_used"] else NO,
        "模型": report["llm_model"] or "未使用",
        "原因": narrative.REASON_TEXT.get(report["llm_reason"], "接口不可用"),
        "数字校验": "通过" if report["guard_ok"] else "未通过",
        "校验数字个数": book.number(report["guard_checked"],
                                    source="report.guard_checked"),
        "章节": [heading for heading in headings
                 if not guard.contains_digits(heading)],
        "未通过项数": book.number(_artifact_failed_count(report),
                                  source="report.counts.failed"),
    })
    return _result("get_report", {"batch": row["id"]}, data, book)


def _artifact_failed_count(report):
    """报告当时记下的未通过项数。读不出来就返回 0，不编。"""
    try:
        counts = json.loads(report["artifact_json"]).get("counts") or {}
        return int(counts.get("failed") or 0)
    except (ValueError, TypeError, KeyError):
        return 0


def generate_report(db, batch=None, use_llm=True, ask=None, generated_at=None,
                    book=None, limits_id_override=None):
    """**唯一有副作用的工具**：出这份诊断报告并入库。重复出会再多一条记录。

    支持两种来源：
    1. 批次有 source_csv 且文件存在 → 走 ai_report.run(csv_path=...)
    2. 否则（工作台直接入库的批次）→ 从 DB 读样本，走 ai_report.run_from_samples()

    limits_id_override：生成报告时人工指定用哪份限值快照（报告区选规格书）。
    传 None 时用批次自身 limits_id。
    """
    book = book or Ledger()
    row = batch_of(db, batch)
    out_dir = config.DATA_DIR
    limits_path, snapshot = _limits_for_report(db, row, out_dir,
                                               limits_id_override)

    csv_path = Path(row["source_csv"]) if row.get("source_csv") else None
    # 批次身份块：报告抬头要写明"哪个批次"，PDF 缩略图也按这个批次取样本
    batch_meta = {"no": "#%s" % row["id"], "name": row["name"],
                  "created_at": row.get("created_at") or ""}
    params = {"article": str(row.get("article") or "")}
    if csv_path and csv_path.is_file():
        result = ai_report.run(csv_path=csv_path, out_dir=out_dir,
                               limits_path=limits_path, use_llm=use_llm, ask=ask,
                               generated_at=generated_at, batch=batch_meta,
                               params=params)
    else:
        # 工作台直接入库的批次：从 DB 读样本
        samples = _samples_of(db, row["id"])
        if not samples:
            raise ToolError("这批没有样本数据，无法出报告。")
        result = ai_report.run_from_samples(samples, out_dir=out_dir,
                                            limits_path=limits_path,
                                            use_llm=use_llm, ask=ask,
                                            generated_at=generated_at,
                                            source="batch_%s" % row["id"],
                                            batch=batch_meta, params=params)

    artifact = result["artifact"]
    report_id, skipped = ingest.attach_report(db, row["id"], out_dir)

    data = {"批次id": row["id"],
            "批次名": book.wrap(row["name"], source="batch.name"),
            "报告id": book.number(report_id, source="report.id") if report_id else "未入库",
            "生成时间": book.wrap(artifact["generated_at"], source="report.time"),
            "用了模型": YES if artifact["llm"]["used"] else NO,
            "未通过项数": book.number(artifact["counts"]["failed"],
                                      source="report.counts.failed"),
            "校验数字个数": book.number(artifact["guard"]["checked"],
                                        source="report.guard_checked"),
            "数字校验": "通过" if artifact["guard"]["ok"] else "未通过",
            "限值来源": book.wrap(artifact["limits"]["source"], source="report.limits"),
            "报告文件": book.wrap(artifact.get("source", ""), source="report.source")}
    if snapshot:
        data["说明"] = ("判定用的是这份限值快照，已落成 %s —— "
                        "保证报告和库里的判定同源。" % SNAPSHOT_NAME)
    if skipped:
        data["入库说明"] = skipped
    return _result("generate_report", {"batch": row["id"], "use_llm": bool(use_llm)},
                   data, book)


def _limits_for_report(db, row, out_dir, limits_id_override=None):
    """出报告用哪份限值：**人工指定/库里快照优先**，没有才退回随包的那份文件。"""
    sid = (limits_id_override if limits_id_override is not None
           else row["limits_id"])
    if sid:
        snapshot = db.get_limits(sid)
        if snapshot:
            path = Path(out_dir) / SNAPSHOT_NAME
            path.write_text(snapshot["content_json"], encoding="utf-8")
            return path, snapshot
    return config.LIMITS_PATH, None


TOOLS = {"list_batches": list_batches, "batch_summary": batch_summary,
         "failed_samples": failed_samples, "find_samples": find_samples,
         "sample_detail": sample_detail, "compare_batches": compare_batches,
         "get_report": get_report, "generate_report": generate_report}

CATALOG = [
    ("list_batches", "有哪些批次、各有多少样本。不知道批次 id 时先调它。", {}),
    ("batch_summary", "某批的计数与每个指标的中位/极值/未通过项数。",
     {"batch": "批次 id，缺省 = 最近导入的那批"}),
    ("failed_samples", "某批的超标清单（试样、指标、数值、限值、偏差）。",
     {"batch": "批次 id，缺省 = 最近导入的那批"}),
    ("find_samples", "按数值条件找样本，比如「CWM 大于某个值的都有谁」。",
     {"batch": "批次 id", "metric": "指标名，如 CWM / CH",
      "op": "比较符，只能 > >= < <= =", "value": "阈值，数字"}),
    ("sample_detail", "某个试样的全部指标，以及有没有核对图。",
     {"batch": "批次 id", "name": "试样名，一字不改地照抄"}),
    ("compare_batches", "两批对比：每个指标的中位数差、未通过项数差。",
     {"batch": "A 批（后一批）", "against": "B 批，缺省 = 上一批"}),
    ("get_report", "某批最近那份诊断报告的情况（结构化摘要，不含正文）。",
     {"batch": "批次 id"}),
    ("generate_report", "**出报告**：跑一遍诊断报告并入库。只在用户明确要求时调。",
     {"batch": "批次 id", "use_llm": "是否用模型写分析，布尔，缺省 true"}),
]


def catalog_text():
    """工具清单的文字版，拼进系统提示词。"""
    lines = []
    for name, description, params in CATALOG:
        lines.append("- %s：%s" % (name, description))
        for key, note in params.items():
            lines.append("    参数 %s：%s" % (key, note))
    return "\n".join(lines)


def call(db, name, args=None, book=None):
    """按名字调工具。出错就抛 ToolError，里面是一句能直接给模型看的人话。"""
    handler = TOOLS.get(str(name or "").strip())
    if handler is None:
        raise ToolError("没有 %r 这个工具。可用的是：%s"
                        % (name, "、".join(sorted(TOOLS))))
    args = dict(args or {})
    args.pop("book", None)          # 记账本由上层传，模型不许自己传
    try:
        return handler(db, book=book, **args)
    except ToolError:
        raise
    except TypeError as exc:
        raise ToolError("工具 %s 的参数不对：%s" % (name, exc))
    except Exception as exc:                           # noqa: BLE001 - 兜底
        raise ToolError("工具 %s 出错：%s" % (name, exc))

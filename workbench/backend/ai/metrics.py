# -*- coding: utf-8 -*-
"""把上游的测量结果适配成统一的指标格式，并（可选）套用限值做判定。

统一指标格式：
    [{"sample": "样本名",
      "status": "ok",
      "metrics": [{"name": "CWM", "value": "431.88", "unit": "px",
                   "pass": "fail", "limit": 470.0, "kind": "upper", "dev": -38.12}]}]

**value 一律是字符串，且原样照抄上游**。"逐位一致"靠字符串全等判定。

工作台（IndustrialYOLO）的 measure_all 返回的指标名是 Ch / Cw / αw / La，
而本模块（含 limits.json）沿用 yolo 项目的 CWM / CH / AW / LA，
所以 from_measures 里做一次名称映射。
"""
import csv
import json
from pathlib import Path

# 工作台指标名 → 本模块指标名（与 limits.json 对齐）
# Bt = Base Thickness 基材厚度（BT 标定锚点, 标称 0.20mm, 一般无限值）
WB_NAME_MAP = {"Ch": "CH", "Cw": "CWM", "αw": "AW", "La": "LA", "Bt": "BT"}

# CSV 列 → (指标名, 单位)。像素列与毫米列二选一，见 _columns_for。
_PX_COLUMNS = [("cwm_px", "CWM", "px"), ("ch_px", "CH", "px")]
_MM_COLUMNS = [("cwm_mm", "CWM", "mm"), ("ch_mm", "CH", "mm")]
# 附注指标：跟着 CH/CWM 一起列出来，但一般没有限值可判
_EXTRA_COLUMNS = [("angle_deg", "倾角", "°"), ("fill_ratio", "面积比", ""),
                  ("n_points", "顶点数", "")]

# 判定结果取值。unknown = 没有判定依据，既不等于合格也不等于不合格。
PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"

# 支撑角硬规则：αw(AW) 大于 30° 即判不合格。与限值文件无关、始终生效
# （角度单位恒为 deg，不存在 px/mm 单位错配问题）。metric 上标 rule 以便
# 报告/问答在限值整体不生效（如单位错配）时仍认可这一项判定。
AW_MAX_DEG = 30.0
AW_RULE = "aw_gt_30"


def unit_of(samples):
    """报告单位跟随上游：有毫米列就用毫米，否则用像素。"""
    for sample in samples:
        for metric in sample["metrics"]:
            if metric["name"] in ("CH", "CWM") and metric["unit"] == "mm":
                return "mm"
    return "px"


def _columns_for(unit):
    head = _MM_COLUMNS if unit == "mm" else _PX_COLUMNS
    return head + _EXTRA_COLUMNS


def _cell(value):
    """CSV 单元格 → 字符串。空值（含 None）返回空串，不返回 "0"。"""
    if value is None:
        return ""
    return str(value).strip()


def from_result_csv(path):
    """读 measure.py 产出的 result.csv，转成统一指标格式。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    unit = "mm" if any(_cell(row.get("cwm_mm")) for row in rows) else "px"

    samples = []
    for row in rows:
        metrics = []
        for column, name, metric_unit in _columns_for(unit):
            value = _cell(row.get(column))
            if value == "":
                continue
            metrics.append({"name": name, "value": value,
                            "unit": metric_unit, "pass": UNKNOWN})
        samples.append({"sample": _cell(row.get("sample")),
                        "status": _cell(row.get("status")) or "unknown",
                        "metrics": metrics})
    return samples


def from_measures(measures, sample_name, status="ok"):
    """把工作台 engine.analyze_file 返回的 measures 列表转成统一指标格式。

    measures: [{name, value, unit, line, pass}, ...]
    value 可能是 float / int / None → 字符串化（None 跳过，不入库）。
    名称按 WB_NAME_MAP 映射到本模块的命名（CWM / CH / AW / LA）。
    """
    metrics = []
    for m in measures:
        name = m.get("name", "")
        mapped = WB_NAME_MAP.get(name, name)
        value = m.get("value")
        if value is None:
            continue
        metrics.append({
            "name": mapped,
            "value": str(value),
            "unit": m.get("unit", ""),
            "pass": _normalize_pass(m.get("pass")),
        })
    return {"sample": sample_name, "status": status, "metrics": metrics}


def from_metrics_json(path):
    """读上游直接给的指标 JSON（已是统一格式，只做一遍规范化）。"""
    with Path(path).open(encoding="utf-8") as handle:
        raw = json.load(handle)

    samples = []
    for entry in raw:
        metrics = []
        for metric in entry.get("metrics", []):
            value = _cell(metric.get("value"))
            if value == "":
                continue
            metrics.append({"name": _cell(metric.get("name")),
                            "value": value,
                            "unit": _cell(metric.get("unit")),
                            "pass": _normalize_pass(metric.get("pass"))})
        samples.append({"sample": _cell(entry.get("sample")),
                        "status": _cell(entry.get("status")) or "ok",
                        "metrics": metrics})
    return samples


def _normalize_pass(value):
    """上游可能写 True/False/"Pass"/"fail"/None，统一成三种取值。"""
    if value is None or value == "":
        return UNKNOWN
    if isinstance(value, bool):
        return PASS if value else FAIL
    text = str(value).strip().lower()
    if text in ("pass", "ok", "true", "合格", "通过"):
        return PASS
    if text in ("fail", "ng", "false", "不合格", "未通过"):
        return FAIL
    return UNKNOWN


def load_limits(path):
    """读限值文件。文件不存在返回 None（不是异常）——没有限值也是合法状态。"""
    path = Path(path)
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        limits = json.load(handle)

    if not isinstance(limits, dict):
        raise ValueError("limits 文件应当是一个 JSON 对象：%s" % path)
    if limits.get("unit") not in ("px", "mm"):
        raise ValueError('limits 文件必须写明 "unit"，取值为 "px" 或 "mm"：%s' % path)
    if not isinstance(limits.get("default", {}), dict):
        raise ValueError('limits 文件的 "default" 必须是一个对象：%s' % path)
    return limits


def _limits_for(limits, name):
    block = (limits.get("default") or {}).get(name)
    if not isinstance(block, dict):
        return None
    lower, upper = block.get("lower"), block.get("upper")
    if lower is None and upper is None:
        return None
    return block


def _apply_aw_rule(samples):
    """支撑角硬规则：AW > 30° 判 Fail，否则判 Pass（若限值没已经判它 Fail）。

    返回不合格项数。规则判过的指标带 rule/limit/kind，PASS 项也带上限值
    30°，让前端和报告能看到"判它用的是哪条"。
    """
    failed = 0
    for sample in samples:
        for metric in sample["metrics"]:
            if metric["name"] != "AW":
                continue
            try:
                value = float(metric["value"])
            except (TypeError, ValueError):
                continue
            metric["rule"] = AW_RULE
            metric["kind"] = "upper"
            metric["limit"] = AW_MAX_DEG
            if value > AW_MAX_DEG:
                metric["pass"] = FAIL
                metric["dev"] = round(value - AW_MAX_DEG, 2)
                failed += 1
            elif metric["pass"] != FAIL:
                metric["pass"] = PASS
                metric["dev"] = None
    return failed


def apply_limits(samples, limits, unit):
    """按限值给指标填 pass，返回判定口径说明。

    只判**有限值**的指标；缺 lower 就不判偏低（不能把缺字段当 0），缺 upper
    同理。边界值算合格。单位对不上则整体不判，并如实记原因。
    支撑角硬规则（AW > 30°）与限值文件无关，始终生效。
    """
    info = {"configured": limits is not None,
            "applied": False,
            "unit": unit,
            "limits_unit": (limits or {}).get("unit"),
            "reason": ""}

    if limits is None:
        info["reason"] = "not_configured"
    elif info["limits_unit"] != unit:
        info["reason"] = "unit_mismatch"
    else:
        info["applied"] = True
        for sample in samples:
            for metric in sample["metrics"]:
                block = _limits_for(limits, metric["name"])
                if block is None:
                    continue
                value = float(metric["value"])
                # 偏差先取整再交给报告：207.1 - 210.0 直接算出来是 -2.9000000000000057
                if block.get("upper") is not None and value > float(block["upper"]):
                    metric.update({"pass": FAIL, "kind": "upper",
                                   "limit": float(block["upper"]),
                                   "dev": round(value - float(block["upper"]), 2)})
                elif block.get("lower") is not None and value < float(block["lower"]):
                    metric.update({"pass": FAIL, "kind": "lower",
                                   "limit": float(block["lower"]),
                                   "dev": round(value - float(block["lower"]), 2)})
                else:
                    metric["pass"] = PASS

    info["aw_rule"] = {"threshold": AW_MAX_DEG,
                       "failed": _apply_aw_rule(samples)}
    return info

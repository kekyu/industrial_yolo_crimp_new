# -*- coding: utf-8 -*-
"""结构化判定：把「哪些项超标」升级成一份可追溯的判断卡。

为什么单独一个模块：
    metrics.apply_limits 只回答"每一项 pass 还是 fail"，回答不了
    "这个结论有几成依据、缺了哪类证据、哪两路证据互相矛盾"。而 LLM 解释
    必须建立在后者之上——否则模型只能复述 ✔/✗，或者自己编原因。

本模块**纯函数、不调 LLM、不做 IO**（对齐 guard.py / geometry.py 的定位）。
结论由规则引擎算，LLM 只能解释，不得改写 verdict/failed_items。

字段与温室项目 GreenMate 的 structured_judgment 对齐：
    verdict / risk_level / failed_items / evidence_status / conflict /
    limitations / generated_by

证据编号沿用 E1–E5 契约：
    E1 当前（本次检出的轮廓与测量值）
    E2 历史（批次趋势；单图判定不读）
    E3 外部（规格书限值 / Rule Card）
    E4 模型（检测模型是否就绪）
    E5 知识（标准条款；判定层不引用）
"""
from workbench.backend.ai import metrics

VERDICT_OK, VERDICT_NG, VERDICT_UNKNOWN = "OK", "NG", "UNKNOWN"
RISK_LOW, RISK_MEDIUM, RISK_HIGH = "low", "medium", "high"

# 领域级失败状态（engine.analyze_file 的返回值）
DEGRADED_STATUSES = ("no_detection", "geometry_error")
# 只检出外轮廓、没检出铜丝时的状态（app.py 会把 partial 映射成这个入库）
PARTIAL_ALIASES = ("partial", "ok_no_strands")

# 判定卡版本号：回归记录里带上它，便于区分口径变更
SCHEMA = "evidenceos.judgment.v1"

# 批次漂移阈值。取"设计公差带的三分之一"量级：HSD-0.64 的 CH 公差带
# 1.9–2.1（0.20mm），0.05mm 约等于带宽的 1/4；角度单列 2°。
# 这两个数是固定阈值，回归记录里会带上，改阈值等于改口径。
DRIFT_MM = 0.05
DRIFT_DEG = 2.0
_DRIFT_THRESHOLD = {"ch": DRIFT_MM, "cw": DRIFT_MM, "la": DRIFT_MM,
                    "aw": DRIFT_DEG}


def normalize_status(status):
    """把 app.py 的入库状态名折回 engine 的三种语义。"""
    status = (status or "").strip()
    if status in PARTIAL_ALIASES:
        return "partial"
    return status or "unknown"


def limits_inconsistent(limits):
    """限值自相矛盾：某指标写了 lower > upper。这种规格书不能拿来判定。"""
    for block in ((limits or {}).get("default") or {}).values():
        if not isinstance(block, dict):
            continue
        lower, upper = block.get("lower"), block.get("upper")
        if lower is None or upper is None:
            continue
        try:
            if float(lower) > float(upper):
                return True
        except (TypeError, ValueError):
            continue
    return False


def trend_from_history(deltas, enough=True, note=None):
    """批次漂移判定：按各指标的阈值归一后取最大偏离项。

    deltas 来自 E2 证据卡的 {ch/cw/la/aw: 末值 - 首值}。单位不同的指标
    不直接比绝对值，先除以各自阈值再比。deltas 只有同一批次内才算得出，
    没有批次归属时调用方传空并给出 note，这里一律标 unavailable。
    """
    if not enough or not deltas:
        return {"status": "unavailable", "metric": None, "delta": None,
                "threshold": None,
                "note": note or "已确认记录不足，无法形成趋势"}
    scored = {}
    for key, delta in deltas.items():
        limit = _DRIFT_THRESHOLD.get(key)
        if limit and delta is not None:
            scored[key] = abs(float(delta)) / limit
    if not scored:
        return {"status": "unavailable", "metric": None, "delta": None,
                "threshold": None, "note": "无可用尺寸序列"}
    key = max(scored, key=scored.get)
    drifting = scored[key] >= 1.0
    return {
        "status": "drifting" if drifting else "stable",
        "metric": key.upper(),
        "delta": deltas.get(key),
        "threshold": _DRIFT_THRESHOLD.get(key),
        "note": ("批次内 %s 累计变化 %.2f，达到漂移阈值 %.2f"
                 % (key.upper(), deltas.get(key), _DRIFT_THRESHOLD.get(key))
                 if drifting else
                 "批次内 %s 变化 %.2f，未达漂移阈值"
                 % (key.upper(), deltas.get(key))),
    }


def _items(sample, want):
    """从统一指标格式里挑出 pass=fail / pass=pass 的项，带上限值与偏差。"""
    rows = []
    for metric in (sample or {}).get("metrics") or []:
        if metric.get("pass") != want:
            continue
        row = {"name": metric.get("name", ""),
               "value": metric.get("value"),
               "unit": metric.get("unit", "")}
        for key in ("limit", "kind", "dev", "rule"):
            if metric.get(key) is not None:
                row[key] = metric[key]
        rows.append(row)
    return rows


def build_evidence_status(status, info, model_ready=True, evidence=None):
    """E1–E5 状态。传入 evidence 时以它为准，缺的补 unavailable。

    单图判定只用到 E1/E3/E4；E2（批次历史）与 E5（知识条款）在这一层
    确实没有参与，如实标 unavailable，不用别的东西冒充。
    """
    if evidence:
        base = dict(evidence)
        base.setdefault("E1", "ok" if status in ("ok", "partial") else "unavailable")
        return {"E%d" % i: base.get("E%d" % i, "unavailable") for i in range(1, 6)}
    return {
        "E1": "ok" if status in ("ok", "partial") else "unavailable",
        "E2": "unavailable",
        "E3": "ok" if info.get("applied") else "unavailable",
        "E4": "ok" if model_ready else "unavailable",
        "E5": "unavailable",
    }


def _limitations(status, info, sample, model_ready):
    """判定限制：每一条都必须对应一个真实缺口，不许写套话。"""
    notes = []
    if status == "no_detection":
        notes.append("未检出压接外轮廓，无法测量任何尺寸项")
    elif status == "geometry_error":
        notes.append("轮廓退化（自交或共点），几何测量失败，未输出数值")
    elif status == "partial":
        notes.append("未检出铜丝内轮廓，αw / La / Bt 无法计算，本次只判 Ch 与 Cw")

    # 一个测量值都没有时，限值比对这一环根本没发生，不要写"限值未生效"
    # ——那会让人以为是规格书出了问题，而实际是图里没有可测的东西。
    if not (sample or {}).get("metrics"):
        pass
    elif not info.get("configured"):
        notes.append("未提供规格书限值文件，尺寸项没有可比对的上下限")
    elif info.get("reason") == "unit_mismatch":
        notes.append("限值单位（%s）与本次测量单位（%s）不一致，尺寸项未做判定"
                     % (info.get("limits_unit"), info.get("unit")))
    elif info.get("reason") == "invalid_limits":
        notes.append("规格书限值自相矛盾（下限大于上限），尺寸项未做判定")
    elif not info.get("applied"):
        notes.append("限值未生效（原因：%s），尺寸项未做判定"
                     % (info.get("reason") or "unknown"))

    has_aw = any(m.get("name") == "AW" for m in (sample or {}).get("metrics") or [])
    if not has_aw:
        notes.append("支撑角 αw 无数值，>30° 硬规则未生效")

    if not model_ready:
        notes.append("检测模型未就绪，本次结果不能作为模型能力证据（E4 不可用）")

    notes.append("本次判定未使用批次历史（E2）与知识条款（E5）；"
                 "E5 只用于解释，不影响结论")
    return notes


def build_judgment(sample, info, limits=None, status="ok", article="",
                   model_ready=True, evidence=None):
    """生成结构化判定卡。

    sample   统一指标格式（metrics.from_measures 的返回）
    info     metrics.apply_limits 的返回（含 configured/applied/unit/reason/aw_rule）
    limits   限值字典；仅用于记录它是否存在，判定已由 info 表达
    status   engine 状态（ok / partial / no_detection / geometry_error）
    article  型号；写进 limits_source，报告据此说明"按哪个规格书判的"
    model_ready  检测模型是否加载成功
    evidence 可选，E1–E5 状态；不传则按 status/info 推导
    """
    status = normalize_status(status)
    info = info or {}
    failed = _items(sample, metrics.FAIL)
    passed = _items(sample, metrics.PASS)

    if status in DEGRADED_STATUSES:
        verdict = VERDICT_UNKNOWN
    elif failed:
        verdict = VERDICT_NG
    elif status == "partial":
        # 缺内轮廓时 αw/La/Bt 全空，即使 Ch/Cw 合格也不能给合格结论
        verdict = VERDICT_UNKNOWN
    elif not info.get("applied"):
        # 没有生效的限值就没有判定依据，pass 只是"没判"，不等于合格
        verdict = VERDICT_UNKNOWN
    elif passed:
        verdict = VERDICT_OK
    else:
        verdict = VERDICT_UNKNOWN

    risk_level = {VERDICT_NG: RISK_HIGH,
                  VERDICT_UNKNOWN: RISK_MEDIUM}.get(verdict, RISK_LOW)

    # 证据冲突：规格书口径与当前测量单位对不上，或规格书自身限值矛盾，
    # 这两种都是"两路证据真的互相矛盾"，必须显式标出来，不能混进 limitations
    # 一带而过。只在确实有指标要比、且 apply_limits 明确拒绝时才算冲突；
    # 无轮廓时 unit_of 默认 px，不能拿它误判成冲突。
    conflict = bool(info.get("reason") in ("unit_mismatch", "invalid_limits")
                    and (sample or {}).get("metrics"))

    return {
        "schema": SCHEMA,
        "verdict": verdict,
        "risk_level": risk_level,
        "failed_items": failed,
        "passed_items": passed,
        "limits_source": {
            "configured": bool(info.get("configured")),
            "applied": bool(info.get("applied")),
            "unit": info.get("unit"),
            "limits_unit": info.get("limits_unit"),
            "reason": info.get("reason", ""),
            "article": article or "",
            "aw_rule": info.get("aw_rule") or {},
        },
        "evidence_status": build_evidence_status(status, info, model_ready,
                                                 evidence),
        "conflict": conflict,
        "limitations": _limitations(status, info, sample, model_ready),
        "generated_by": "rule_engine",
    }

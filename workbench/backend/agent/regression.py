# -*- coding: utf-8 -*-
"""固定回归：10 个冻结案例，逐例比对结构化判定。

为什么要有固定回归：
    P1–P3 把判定、证据、追溯做出来了，但都是"跑一次看一次"。改了限值口径、
    改了漂移阈值、改了证据状态推导，没人能证明旧结论没被带偏。这里把
    10 个案例的条件（图、轮廓、型号、限值、历史）全部写死，每次跑都产出
    一份带 run_id 的记录，和新版结果逐字段比对。

10 个案例分五组（每组两例）：
    稳定 2    同一条件重复跑，结论必须是 OK
    漂移 2    同条件 + 不同的批次历史，漂移判定必须给出 drifting / stable
    外部 2    同条件 + 换规格书（收紧 / 缺失），结论必须跟着变
    分歧 2    单位错配 / 限值自相矛盾，必须标 conflict 而不是硬判
    退化 2    缺内轮廓 / 几何失败，必须如实降级，不许给合格结论

**只定义案例与比对规则，不执行判定**：跑图由 app.py 注入的 runner 负责，
这样回归层不依赖 FastAPI、也不依赖真实模型推理（几何是确定的）。
"""
import json
import os
from datetime import datetime
from pathlib import Path

from workbench.backend.ai import judgment
from workbench.backend.agent import trace

PROJECT = Path(__file__).resolve().parent.parent.parent.parent
REGRESSION_DIR = PROJECT / "regression_runs"

SCHEMA = "evidenceos.regression.v1"

# 固定几何：外轮廓 480×300 px，内轮廓内缩 30 px。
# 按 BT=0.20mm 反算得 mm_per_pixel≈0.006667，Ch=300px→2.00mm、Cw=480px→3.20mm，
# 正好落在 HSD-0.64 的 CH 1.9–2.1 / CWM 3.0–3.4 内。
_OUTER = [[0, 0], [480, 0], [480, 300], [0, 300]]
_INNER = [[30, 30], [450, 30], [450, 270], [30, 270]]
# 边界案例：只把高度拉到 315 px，Ch 落到上限 2.1mm（边界值算合格）
_OUTER_EDGE = [[0, 0], [480, 0], [480, 315], [0, 315]]
_INNER_EDGE = [[30, 30], [450, 30], [450, 285], [30, 285]]

# 自定义限值（不落盘，随案例固定）。R05 收紧 CH 上限，R07 故意用 px 单位
# 制造单位错配，R08 故意让 CH 下限大于上限，R09 让像素测量也能被判。
_LIMITS_TIGHT = {
    "schema": "crimp.limits/1", "unit": "mm",
    "default": {"CH": {"lower": 1.9, "upper": 1.95},
                "CWM": {"lower": 3.0, "upper": 3.4}},
}
_LIMITS_PX = {
    "schema": "crimp.limits/1", "unit": "px",
    "default": {"CH": {"lower": 280, "upper": 320},
                "CWM": {"lower": 460, "upper": 500}},
}
_LIMITS_CONTRADICT = {
    "schema": "crimp.limits/1", "unit": "mm",
    "default": {"CH": {"lower": 2.2, "upper": 1.9},
                "CWM": {"lower": 3.0, "upper": 3.4}},
}

_DRIFT_HISTORY = [1.95, 1.98, 2.01, 2.04, 2.07]
_FLAT_HISTORY = [2.00, 2.01, 2.00, 2.00, 2.00]


def _history(values):
    """批次历史：只给 Ch 造序列，Cw 保持等值，避免第二个指标抢漂移焦点。"""
    return [{"ch": v, "cw": 3.2} for v in values]


CASES = [
    {"case_id": "R01", "group": "stable", "label": "同条件合格",
     "kind": "geometry", "article": "HSD-0.64",
     "outer": _OUTER, "inner": _INNER, "limits_mode": "article",
     "expect": {"status": "ok", "verdict": "OK", "failed_items": [],
                "conflict": False, "limits_applied": True,
                "evidence": {"E1": "ok", "E3": "ok"}}},

    {"case_id": "R02", "group": "stable", "label": "边界值算合格",
     "kind": "geometry", "article": "HSD-0.64",
     "outer": _OUTER_EDGE, "inner": _INNER_EDGE, "limits_mode": "article",
     "expect": {"status": "ok", "verdict": "OK", "failed_items": [],
                "conflict": False, "limits_applied": True,
                "evidence": {"E1": "ok", "E3": "ok"}}},

    {"case_id": "R03", "group": "drift", "label": "批次漂移",
     "kind": "geometry", "article": "HSD-0.64",
     "outer": _OUTER, "inner": _INNER, "limits_mode": "article",
     "history": _history(_DRIFT_HISTORY),
     "expect": {"status": "ok", "verdict": "OK", "failed_items": [],
                "conflict": False, "limits_applied": True,
                "trend_status": "drifting", "trend_metric": "CH",
                "evidence": {"E1": "ok", "E2": "ok", "E3": "ok"}}},

    {"case_id": "R04", "group": "drift", "label": "同条件不漂移",
     "kind": "geometry", "article": "HSD-0.64",
     "outer": _OUTER, "inner": _INNER, "limits_mode": "article",
     "history": _history(_FLAT_HISTORY),
     "expect": {"status": "ok", "verdict": "OK", "failed_items": [],
                "conflict": False, "limits_applied": True,
                "trend_status": "stable",
                "evidence": {"E1": "ok", "E2": "ok", "E3": "ok"}}},

    {"case_id": "R05", "group": "external", "label": "规格收紧后不合格",
     "kind": "geometry", "article": "HSD-0.64",
     "outer": _OUTER, "inner": _INNER, "limits_mode": "custom",
     "limits": _LIMITS_TIGHT,
     "expect": {"status": "ok", "verdict": "NG", "failed_items": ["CH"],
                "conflict": False, "limits_applied": True,
                "evidence": {"E1": "ok", "E3": "ok"}}},

    {"case_id": "R06", "group": "external", "label": "无限值时不下结论",
     "kind": "geometry", "article": "HSD-0.64",
     "outer": _OUTER, "inner": _INNER, "limits_mode": "none",
     "expect": {"status": "ok", "verdict": "UNKNOWN", "failed_items": [],
                "conflict": False, "limits_applied": False,
                "limits_reason": "not_configured",
                "evidence": {"E1": "ok", "E3": "unavailable"}}},

    {"case_id": "R07", "group": "disagreement", "label": "限值单位与测量单位错配",
     "kind": "geometry", "article": "HSD-0.64",
     "outer": _OUTER, "inner": _INNER, "limits_mode": "custom",
     "limits": _LIMITS_PX,
     "expect": {"status": "ok", "verdict": "UNKNOWN", "failed_items": [],
                "conflict": True, "limits_applied": False,
                "limits_reason": "unit_mismatch",
                "evidence": {"E1": "ok", "E3": "ok"}}},

    {"case_id": "R08", "group": "disagreement", "label": "规格书限值自相矛盾",
     "kind": "geometry", "article": "HSD-0.64",
     "outer": _OUTER, "inner": _INNER, "limits_mode": "custom",
     "limits": _LIMITS_CONTRADICT,
     "expect": {"status": "ok", "verdict": "UNKNOWN", "failed_items": [],
                "conflict": True, "limits_applied": False,
                "limits_reason": "invalid_limits",
                "evidence": {"E1": "ok", "E3": "ok"},
                "limitations_contains": ["自相矛盾"]}},

    {"case_id": "R09", "group": "degraded", "label": "缺内轮廓只判 Ch/Cw",
     "kind": "geometry", "article": "HSD-0.64",
     "outer": _OUTER, "inner": None, "limits_mode": "custom",
     "limits": _LIMITS_PX,
     "expect": {"status": "partial", "verdict": "UNKNOWN", "failed_items": [],
                "conflict": False, "limits_applied": True,
                "evidence": {"E1": "ok", "E3": "ok"},
                "limitations_contains": ["未检出铜丝内轮廓"]}},

    {"case_id": "R10", "group": "degraded", "label": "几何失败（强制失败状态）",
     "kind": "forced", "status": "geometry_error", "article": "HSD-0.64",
     "limits_mode": "none",
     "expect": {"status": "geometry_error", "verdict": "UNKNOWN",
                "failed_items": [], "conflict": False,
                "limits_applied": False,
                "evidence": {"E1": "unavailable", "E3": "unavailable"}}},
]

# 期望字段名 → 响应里的取值路径。没列进来的期望字段一律不参与比对。
_FIELD_PATHS = {
    "status": "status",
    "verdict": "structured_judgment.verdict",
    "conflict": "structured_judgment.conflict",
    "limits_applied": "structured_judgment.limits_source.applied",
    "limits_reason": "structured_judgment.limits_source.reason",
    "trend_status": "structured_judgment.trend.status",
    "trend_metric": "structured_judgment.trend.metric",
}


def new_regression_id(now=None):
    """REG-YYYYMMDD-HHMMSS-xxxx。一次完整回归一个新编号。"""
    now = now or datetime.now()
    return "REG-%s-%s" % (now.strftime("%Y%m%d-%H%M%S"), os.urandom(2).hex())


def case_image(case):
    """案例的固定图：同尺寸永远产出同一份 PNG 字节，指纹才能稳定。"""
    import cv2
    import numpy as np
    canvas = np.full((480, 640, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("回归案例图编码失败")
    return buf.tobytes()


def _dig(obj, path):
    cur = obj
    for key in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _names(items):
    return [item.get("name") for item in (items or [])]


def check_case(case, res):
    """按 expect 逐字段比对，返回 [{field, expected, actual, ok}]。"""
    expect = case.get("expect") or {}
    checks = []

    for field, path in _FIELD_PATHS.items():
        if field not in expect:
            continue
        actual = _dig(res, path)
        checks.append({"field": field, "expected": expect[field],
                       "actual": actual, "ok": actual == expect[field]})

    if "failed_items" in expect:
        actual = _names(_dig(res, "structured_judgment.failed_items"))
        checks.append({"field": "failed_items", "expected": expect["failed_items"],
                       "actual": actual, "ok": actual == expect["failed_items"]})

    for cid, want in (expect.get("evidence") or {}).items():
        actual = _dig(res, "structured_judgment.evidence_status.%s" % cid)
        checks.append({"field": "evidence.%s" % cid, "expected": want,
                       "actual": actual, "ok": actual == want})

    notes = _dig(res, "structured_judgment.limitations") or []
    for text in expect.get("limitations_contains") or []:
        hit = any(text in str(note) for note in notes)
        checks.append({"field": "limitations", "expected": "含「%s」" % text,
                       "actual": "含" if hit else "未包含", "ok": hit})
    return checks


def _model_version(results):
    """从任一案例的 E4 证据取模型版本，保证回归记录能对应到具体权重。"""
    for item in results:
        for card in item.get("evidence") or []:
            if card.get("id") != "E4":
                continue
            sha = (card.get("payload") or {}).get("sha256")
            if sha:
                return "yolo11m-seg@%s" % sha[:12], sha
    return None, None


def run_regression(runner, now=None):
    """跑完 10 个案例，返回一份完整的回归记录（不落盘）。

    runner(case) -> 检测响应（含 structured_judgment / evidence / run_id）。
    """
    now = now or datetime.now()
    results = []
    for case in CASES:
        try:
            res = runner(case)
            error = None
        except Exception as exc:                   # 单例炸了不能吞掉整轮回归
            res, error = {}, "%s: %s" % (type(exc).__name__, exc)
        checks = check_case(case, res)
        judgment_card = res.get("structured_judgment") or {}
        results.append({
            "case_id": case["case_id"],
            "group": case["group"],
            "label": case["label"],
            "kind": case["kind"],
            "passed": (error is None and all(c["ok"] for c in checks)),
            "checks": checks,
            "run_id": res.get("run_id"),
            "condition_fingerprint": res.get("condition_fingerprint"),
            "status": res.get("status"),
            "verdict": judgment_card.get("verdict"),
            "trend": judgment_card.get("trend"),
            "evidence": res.get("evidence") or [],
            "error": error,
        })

    model_version, model_sha = _model_version(results)
    passed = sum(1 for item in results if item["passed"])
    return {
        "schema": SCHEMA,
        "regression_id": new_regression_id(now),
        "created_at": now.isoformat(timespec="seconds"),
        "record_type": "regression_run",
        "app_version": trace.APP_VERSION,
        "model_version": model_version,
        "model_artifact_sha256": model_sha,
        "thresholds": {"drift_mm": judgment.DRIFT_MM,
                       "drift_deg": judgment.DRIFT_DEG,
                       "aw_max_deg": 30.0},
        "case_count": len(results),
        "passed_count": passed,
        "failed_count": len(results) - passed,
        "run_ids": [item["run_id"] for item in results if item["run_id"]],
        "cases": results,
    }


def save_run(record):
    """落盘 regression_runs/{regression_id}.json，返回路径。"""
    REGRESSION_DIR.mkdir(parents=True, exist_ok=True)
    path = REGRESSION_DIR / ("%s.json" % record["regression_id"])
    with path.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=1)
    return path


def load_run(regression_id):
    """读回一份回归记录；不存在返回 None（不是异常）。"""
    path = REGRESSION_DIR / ("%s.json" % regression_id)
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def list_runs(limit=10):
    """最近若干轮回归摘要（按文件修改时间倒序）。"""
    if not REGRESSION_DIR.is_dir():
        return []
    files = sorted(REGRESSION_DIR.glob("REG-*.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    rows = []
    for path in files:
        try:
            with path.open(encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            continue
        rows.append({
            "regression_id": record.get("regression_id"),
            "created_at": record.get("created_at"),
            "app_version": record.get("app_version"),
            "model_version": record.get("model_version"),
            "case_count": record.get("case_count"),
            "passed_count": record.get("passed_count"),
            "failed_count": record.get("failed_count"),
        })
    return rows

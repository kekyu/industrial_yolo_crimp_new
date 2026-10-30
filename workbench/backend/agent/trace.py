# -*- coding: utf-8 -*-
"""检测追溯：一次检测 = 一个 run_id + 一份可回放的 JSON。

为什么要有追溯：
    P1 出了判定卡，P2 出了证据卡，但都只活在响应里——刷新页面就没了，
    事后无法回答"这张图当时为什么判 NG"。追溯把输入、证据、判定、解释
    按固定结构落盘，任何一条结论都能按 run_id 重新展开。

四视图（对齐 GreenMate B07 的四视图结构）：
    overview   结论概览（判了什么、有没有冲突、缺什么）
    evidence   E1–E5 证据卡
    reasoning  从证据到结论的规则链（每一步的依据）
    timeline   阶段时间线（检出 → 标定 → 比对 → 判定）

**只记录既有事实**：本模块不重新判定、不重新推理、不补造步骤。
"""
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent.parent.parent
TRACE_DIR = PROJECT / "traces"

# 版本基线：口径一改就换，回归记录据此区分
APP_VERSION = "crimp.evidenceos.p4"

OK, UNAVAILABLE = "ok", "unavailable"


def new_run_id(now=None):
    """RUN-YYYYMMDD-HHMMSS-xxxx。每次正式运行一个新编号，不复用。"""
    now = now or datetime.now()
    return "RUN-%s-%s" % (now.strftime("%Y%m%d-%H%M%S"),
                          os.urandom(2).hex())


def fingerprint(obj):
    """固定条件指纹：输入 + 限值规范化后做 SHA256，取前 12 位。

    同一张图 + 同一份限值 + 同一组测量值 → 指纹相同，用于回归判断
    "这次跑的是不是同一个固定条件"。
    """
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def _evidence_of(cards, cid):
    return next((c for c in cards if c.get("id") == cid), None)


def _reasoning(cards, judgment):
    """规则链：每一步都写清依据哪个证据、结果是什么，不写没有过的步骤。"""
    e1 = _evidence_of(cards, "E1") or {}
    e3 = _evidence_of(cards, "E3") or {}
    src = judgment.get("limits_source") or {}
    aw_rule = src.get("aw_rule") or {}
    payload1 = e1.get("payload") or {}
    measures = payload1.get("measures") or []

    steps = [{
        "no": 1, "title": "轮廓检出",
        "desc": "模型检出压接外轮廓与铜丝内轮廓",
        "basis": ["E4"], "result": payload1.get("status"),
    }]
    if measures:
        steps.append({
            "no": 2, "title": "几何测量",
            "desc": "按外/内轮廓计算 Ch、Cw、αw、La、Bt",
            "basis": ["E1"],
            "result": "、".join("%s=%s" % (m.get("name"), m.get("value"))
                                for m in measures if m.get("value") is not None),
        })
    calib = payload1.get("calibration") or {}
    if calib:
        steps.append({
            "no": 3, "title": "标定换算",
            "desc": "以基材厚度 BT 标定每张图的 mm_per_pixel",
            "basis": ["E1", "E5"],
            "result": calib.get("mm_per_pixel"),
        })
    steps.append({
        "no": len(steps) + 1, "title": "限值比对",
        "desc": "按型号限值逐项比较尺寸",
        "basis": ["E3"],
        "result": ("已生效" if src.get("applied")
                   else "未生效：%s" % (src.get("reason") or "unknown")),
    })
    steps.append({
        "no": len(steps) + 1, "title": "硬规则",
        "desc": "αw > 30° 直接判不合格，与限值无关",
        "basis": ["E1", "E5"],
        "result": "触发 %s 项" % (aw_rule.get("failed") or 0),
    })
    steps.append({
        "no": len(steps) + 1, "title": "结论",
        "desc": "规则引擎给出结构化判定，LLM 只能解释不得改写",
        "basis": ["E1", "E3", "E4"],
        "result": judgment.get("verdict"),
    })
    return {"steps": steps}


def _timeline(time_cost, judgment):
    """阶段时间线。拿不到分阶段时间就只列阶段，不编时间戳。"""
    stages = [
        ("检出", "模型输出轮廓"),
        ("测量", "几何测量与标定"),
        ("比对", "限值比对与硬规则"),
        ("判定", judgment.get("verdict")),
    ]
    events = [{"seq": index + 1, "stage": stage, "note": note}
              for index, (stage, note) in enumerate(stages)]
    return {"events": events, "time_cost": time_cost}


def _overview(cards, judgment):
    ok_count = sum(1 for c in cards if c.get("status") == OK)
    return {
        "verdict": judgment.get("verdict"),
        "risk_level": judgment.get("risk_level"),
        "conflict": judgment.get("conflict"),
        "failed_items": judgment.get("failed_items") or [],
        "evidence_ok": "%d/%d" % (ok_count, len(cards)),
        "unavailable": [c.get("id") for c in cards
                        if c.get("status") != OK],
        "limitations": judgment.get("limitations") or [],
    }


def build_trace(res, article="", model_path=None, app_version=APP_VERSION,
                now=None):
    """响应字典 → 追溯记录。判空由调用方保证（没判定也照样留痕）。"""
    cards = res.get("evidence") or []
    judgment = res.get("structured_judgment") or {}
    measures = [{k: m.get(k) for k in ("name", "value", "unit", "pass")}
                for m in (res.get("measures") or [])]
    calib = res.get("calibration") or {}
    e3 = (_evidence_of(cards, "E3") or {}).get("payload") or {}
    e4 = (_evidence_of(cards, "E4") or {}).get("payload") or {}

    now = now or datetime.now()
    run_id = new_run_id(now)
    model_sha = e4.get("sha256")
    model_version = ("yolo11m-seg@%s" % model_sha[:12]) if model_sha else None

    inputs = {
        "image_hash": res.get("image_hash"),
        "status": res.get("status"),
        "measures": measures,
        "calibration": calib,
        "time_cost": res.get("time_cost"),
        "reused": res.get("reused"),
    }
    limits_block = {
        "unit": e3.get("unit"),
        "default": e3.get("default") or {},
        "path": e3.get("path"),
    }

    trace = {
        "run_id": run_id,
        "created_at": now.isoformat(timespec="seconds"),
        "record_type": "detection_trace",
        "app_version": app_version,
        "model_version": model_version,
        "model_artifact_sha256": model_sha,
        "article": article or "",
        "image_hash": res.get("image_hash"),
        "status": res.get("status"),
        "inputs": inputs,
        "limits": limits_block,
        "evidence": cards,
        "judgment": judgment,
        "llm": {"status": "skipped", "model": None, "text": None},
    }
    # 指纹只取"固定条件"：同一张图、同一份限值、同一组测量值 → 指纹必须相同。
    # 耗时、复用来源这类运行期信息不进指纹，否则每跑一次就变，回归没法比对。
    trace["condition_fingerprint"] = fingerprint({
        "image_hash": inputs["image_hash"],
        "status": inputs["status"],
        "article": trace["article"],
        "measures": inputs["measures"],
        "mm_per_pixel": calib.get("mm_per_pixel"),
        "limits": {"unit": limits_block["unit"],
                   "default": limits_block["default"]},
    })
    trace["views"] = {
        "overview": _overview(cards, judgment),
        "evidence": {"cards": cards},
        "reasoning": _reasoning(cards, judgment),
        "timeline": _timeline(res.get("time_cost"), judgment),
    }
    return trace


def save_trace(trace):
    """落盘 traces/{run_id}.json，返回路径。"""
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    path = TRACE_DIR / ("%s.json" % trace["run_id"])
    with path.open("w", encoding="utf-8") as handle:
        json.dump(trace, handle, ensure_ascii=False, indent=1)
    return path


def load_trace(run_id):
    """读回一份追溯；不存在返回 None（不是异常）。"""
    path = TRACE_DIR / ("%s.json" % run_id)
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def list_traces(limit=20):
    """最近若干条追溯摘要（按文件修改时间倒序）。"""
    if not TRACE_DIR.is_dir():
        return []
    files = sorted(TRACE_DIR.glob("RUN-*.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    rows = []
    for path in files:
        try:
            with path.open(encoding="utf-8") as handle:
                trace = json.load(handle)
        except (OSError, ValueError):
            continue
        judgment = trace.get("judgment") or {}
        rows.append({
            "run_id": trace.get("run_id"),
            "created_at": trace.get("created_at"),
            "article": trace.get("article"),
            "status": trace.get("status"),
            "verdict": judgment.get("verdict"),
            "risk_level": judgment.get("risk_level"),
            "image_hash": trace.get("image_hash"),
            "app_version": trace.get("app_version"),
            "model_version": trace.get("model_version"),
        })
    return rows

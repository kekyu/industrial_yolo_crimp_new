# -*- coding: utf-8 -*-
"""证据卡：把一次检测涉及的 E1–E5 五路证据摊开成可读的结构。

为什么要有证据卡：
    判定卡只说"结论是什么"，说不清"凭什么"。评委/复核者要的是：
    这条结论用了哪几路证据、哪一路没拿到、哪一路和结论对着干。
    这正是温室项目 GreenMate 的 evidence_views 在做的事，这里按工业口径重写。

E1 当前  本次检出的轮廓与测量值（含标定）
E2 历史  人工确认入库的批次序列（模具磨损导致的尺寸漂移）
E3 外部  规格书限值（Rule Card 抽取 → limits_<型号>.json）
E4 模型  检测模型本体（路径、SHA256、输入尺寸）
E5 知识  压接工艺条款（解释用，不参与判定）

**本模块不做判定**，只陈述证据；判定在 judgment.py，解释在 LLM 层。
"""
import hashlib
from datetime import datetime
from functools import lru_cache
from pathlib import Path

OK, UNAVAILABLE = "ok", "unavailable"

# E5 知识条款：全部来自项目内已有的工艺结论（crimp_measure/docs/design.md），
# 不引入外部未核实标准。LLM 解释时按 id 引用，不允许自行扩写。
KNOWLEDGE = [
    {"id": "K1", "title": "CH 与 CW 的定义",
     "text": "CH 为压接高度（高度方向），CW/CWM 为压接宽度（宽度方向），"
             "两者均取外轮廓最小外接矩形的边长，不从股线内部拟合。",
     "source": "crimp_measure/docs/design.md"},
    {"id": "K2", "title": "αw 支撑角硬规则",
     "text": "αw 为股线与水平方向的夹角，大于 30° 即判不合格；"
             "该规则与规格书限值无关，始终生效。",
     "source": "crimp_measure/docs/design.md"},
    {"id": "K3", "title": "La 压接长度",
     "text": "La 沿股线方向取外轮廓长度，用于判断压接区是否覆盖到位。",
     "source": "crimp_measure/docs/design.md"},
    {"id": "K4", "title": "为什么只报 CWM 不报真 CW",
     "text": "真切向宽度受股线排布影响，拟合半径离散度约为现状的 2.38 倍，"
             "且会出现违反 CW ≤ CWM 下界的样本，因此本系统只报 CWM。",
     "source": "crimp_measure/docs/design.md"},
]


@lru_cache(maxsize=8)
def _sha256_of(path, mtime, size):
    """模型文件指纹。按 (路径, mtime, 大小) 缓存，模型不换就不重复读 100MB。"""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path):
    """文件 SHA256；不存在返回 None。"""
    path = Path(path)
    if not path.is_file():
        return None
    stat = path.stat()
    return _sha256_of(str(path), stat.st_mtime, stat.st_size)


def _stamp_of(path):
    """文件时间戳 → ISO 字符串，作为证据的 retrieved_at。"""
    if not path:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime).isoformat(
        timespec="seconds")


def _card(cid, kind, title, status, provider, data_kind,
          retrieved_at=None, stance=UNAVAILABLE, summary="",
          payload=None, limitations=None):
    return {
        "id": cid,
        "kind": kind,
        "title": title,
        "status": status,
        "provider": provider,
        "data_kind": data_kind,
        "retrieved_at": retrieved_at or datetime.now().isoformat(
            timespec="seconds"),
        "stance": stance if status == OK else UNAVAILABLE,
        "summary": summary,
        "payload": payload or {},
        "limitations": limitations or [],
    }


def _e1_current(analysis, verdict=None):
    analysis = analysis or {}
    status = analysis.get("status") or "unknown"
    measures = analysis.get("measures") or []
    available = status in ("ok", "partial")
    stance = {"NG": "oppose", "OK": "support"}.get(verdict or "", "neutral")

    notes = []
    if status == "no_detection":
        notes.append("未检出压接外轮廓")
    elif status == "geometry_error":
        notes.append("轮廓退化（自交或共点），几何测量失败")
    elif status == "partial":
        notes.append("未检出铜丝内轮廓，αw / La / Bt 缺失")

    summary = "未输出测量值" if not measures else "；".join(
        "%s=%s%s" % (m.get("name"), m.get("value"), m.get("unit") or "")
        for m in measures if m.get("value") is not None)
    return _card(
        "E1", "current", "当前检测", OK if available else UNAVAILABLE,
        "YOLO11m-seg（models/best.onnx）", "detection",
        retrieved_at=analysis.get("analysis_time"),
        stance=stance if available else UNAVAILABLE,
        summary=summary,
        payload={"status": status,
                 "measures": [{k: m.get(k) for k in
                               ("name", "value", "unit", "pass")}
                              for m in measures],
                 "calibration": analysis.get("calibration"),
                 "time_cost": analysis.get("time_cost")},
        limitations=notes)


def _e2_history(store, limit=50, article=None, batch_id=None):
    """批次历史证据卡。

    只有拿到 batch_id（同一批次）才计算尺寸变化量并参与漂移判定；
    单图检测没有批次归属，窗口里混的是不同样本/型号，差值不是"漂移"，
    因此 scope=global 时只展示历史，不给 deltas。
    """
    scope = "batch" if batch_id is not None else "global"
    if store is None:
        return _card("E2", "history", "批次历史", UNAVAILABLE,
                     "detection_records（未连接）", "batch",
                     summary="未连接人工确认数据库",
                     limitations=["未连接人工确认数据库"])

    try:
        points = store.detection_trend(limit=limit, article=article or None,
                                       batch_id=batch_id)
        stats = store.detection_stats()
    except Exception as exc:                       # 库坏了不能拖垮检测
        return _card("E2", "history", "批次历史", UNAVAILABLE,
                     "detection_records（读取失败）", "batch",
                     summary="读取失败",
                     limitations=["读取失败：%s" % exc])

    enough = len(points) >= 2
    deltas = {}
    if scope == "batch":
        for key in ("ch", "cw", "la", "aw"):
            values = [p.get(key) for p in points if p.get(key) is not None]
            if len(values) >= 2:
                deltas[key] = round(values[-1] - values[0], 2)
    notes = [] if enough else ["已确认记录不足 2 条，无法形成趋势"]
    if scope == "global":
        notes.append("历史记录无批次归属，本卡只作查看，不参与漂移判定")
    if enough and scope == "batch":
        summary = "同批次近 %d 条记录，尺寸变化 %s" % (len(points), deltas)
    elif enough:
        summary = "近 %d 条记录（无批次归属，不判漂移）" % len(points)
    else:
        summary = "无可用历史"
    return _card(
        "E2", "history", "批次历史", OK if enough else UNAVAILABLE,
        "detection_records（人工确认入库）", "batch",
        retrieved_at=points[-1].get("time") if points else None,
        stance="neutral" if enough else UNAVAILABLE,
        summary=summary,
        payload={"scope": scope,
                 "window": {"size": limit, "used": len(points),
                            "from": points[0]["time"] if points else None,
                            "to": points[-1]["time"] if points else None},
                 "points": points, "deltas": deltas,
                 "stats": stats},
        limitations=notes)


def _e3_spec(article, limits, limits_path):
    configured = limits is not None
    provider = ("Rule Card 规格书抽取" if article
                else "全局限值文件（未绑定型号）")
    notes = [] if configured else ["未提供规格书限值文件"]

    default = (limits or {}).get("default") or {}
    covered = [name for name, block in default.items()
               if isinstance(block, dict)
               and (block.get("lower") is not None or block.get("upper") is not None)]
    return _card(
        "E3", "external", "规格书限值", OK if configured else UNAVAILABLE,
        provider, "spec",
        retrieved_at=_stamp_of(limits_path),
        stance="neutral" if configured else UNAVAILABLE,
        summary=("%s 型号 %s，单位 %s" % (provider, article or "-",
                                        (limits or {}).get("unit"))
                 if configured else "无限值，尺寸项无法判定"),
        payload={"article": article,
                 "unit": (limits or {}).get("unit"),
                 "schema": (limits or {}).get("schema"),
                 "base_thickness_mm": (limits or {}).get("base_thickness_mm"),
                 "default": default,
                 "covered_items": covered,
                 "path": str(limits_path) if limits_path else None},
        limitations=notes)


def _e4_model(model_path, model_ready=True):
    path = Path(model_path) if model_path else None
    ready = bool(model_ready and path and path.is_file())
    notes = [] if ready else ["模型未就绪（models/best.onnx 不存在或加载失败）"]
    return _card(
        "E4", "model", "检测模型", OK if ready else UNAVAILABLE,
        "models/best.onnx（ONNX Runtime CPU）", "model",
        retrieved_at=_stamp_of(path) if path else None,
        stance="neutral" if ready else UNAVAILABLE,
        summary=(("%s，%d 字节" % (path.name, path.stat().st_size))
                 if ready else "未加载"),
        payload={"path": str(path) if path else None,
                 "sha256": file_sha256(path) if ready else None,
                 "size_bytes": path.stat().st_size if ready else None},
        limitations=notes)


def _e5_knowledge():
    return _card(
        "E5", "knowledge", "工艺知识条款", OK,
        "crimp_measure/docs/design.md", "knowledge",
        stance="neutral",
        summary="已载入 %d 条工艺条款（仅用于解释，不参与判定）" % len(KNOWLEDGE),
        payload={"items": KNOWLEDGE})


def build_evidence(analysis=None, article="", limits=None, limits_path=None,
                   model_path=None, model_ready=True, store=None,
                   verdict=None, history_limit=50, batch_id=None):
    """组装 E1–E5 证据卡，顺序固定。"""
    return [
        _e1_current(analysis, verdict),
        _e2_history(store, history_limit, article=article, batch_id=batch_id),
        _e3_spec(article, limits, limits_path),
        _e4_model(model_path, model_ready),
        _e5_knowledge(),
    ]


def status_map(cards):
    """证据卡 → judgment 用的 {E1..E5: ok|unavailable}。"""
    return {"E%d" % i: next((c["status"] for c in cards
                             if c["id"] == "E%d" % i), UNAVAILABLE)
            for i in range(1, 6)}


def limits_path_for(article):
    """型号 → 限值文件路径；没有型号回退全局限值。"""
    from workbench.backend.ai import ai_config, rulecard
    return rulecard.limits_file_for(article) or ai_config.LIMITS_PATH

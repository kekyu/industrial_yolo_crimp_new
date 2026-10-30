# -*- coding: utf-8 -*-
"""把平台产物灌进库：result.csv / limits.json / ai_report.json → SQLite。

两种入口：
    ingest_batch(db, csv_path=...)        —— 从 CSV 读（兼容 yolo 项目流程）
    ingest_from_samples(db, samples, ...) —— 直接接工作台 measures 转成的样本列表

判定沿用 ``metrics.apply_limits``，和 B2 用同一套代码——**本层不自己判**，
所以库里看到的 pass/fail 和报告里的一模一样。

重复导入同一批不会产生重复行：批次按名字去重，样本按 (批次, 样本名) 去重，
指标整批替换。
"""
import json
from datetime import datetime
from pathlib import Path

from workbench.backend.ai import ai_config as config
from workbench.backend.ai import metrics
from workbench.backend.ai import narrative

REPORT_JSON = "ai_report.json"
REPORT_MD = "ai_report.md"
OVERLAY_DIRNAME = "overlay"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def default_batch_name(csv_path):
    """批次名默认取 CSV 的修改时间——重跑测量就自然是一批新的。"""
    stamp = datetime.fromtimestamp(Path(csv_path).stat().st_mtime)
    return stamp.strftime("%Y-%m-%d %H:%M:%S")


def _limits_snapshot(limits_path, created_at):
    """把限值文件原样读成快照。文件不存在返回 None（没有限值是合法状态）。"""
    path = Path(limits_path)
    if not path.is_file():
        return None
    content = path.read_text(encoding="utf-8")
    limits = metrics.load_limits(path)
    note = limits.get("note", "")
    return {"name": path.name, "unit": limits["unit"], "content_json": content,
            "note": note, "is_example": "示例值" in note,
            "created_at": created_at}


def _single_bound(limits, name):
    """合格项要标"判它用的那个限值"。上下限都在（range 块）时返回空，
    因为那时标"上限"是错的，不如不标——库里有整份快照兜底。
    """
    block = (limits or {}).get("default", {}).get(name)
    if not isinstance(block, dict):
        return None, None
    upper, lower = block.get("upper"), block.get("lower")
    if upper is not None and lower is not None:
        return None, None
    if upper is not None:
        return upper, "upper"
    if lower is not None:
        return lower, "lower"
    return None, None


def _find_image(name, image_dir):
    """找样本的原始图（有就记路径，没有就空着）。"""
    if image_dir is None:
        return ""
    directory = Path(image_dir)
    for suffix in IMAGE_SUFFIXES:
        candidate = directory / (name + suffix)
        if candidate.is_file():
            return str(candidate)
    return ""


def _report_belongs_to(artifact, csv_path):
    """报告是不是这一批的。"""
    source = artifact.get("source")
    if not source:
        return False
    try:
        return Path(source).resolve() == Path(csv_path).resolve()
    except OSError:
        return False


def _load_report(out_dir, csv_path):
    """读 B2 的两份产物。json 不在就返回 None，md 缺失只影响正文。"""
    json_path = Path(out_dir) / REPORT_JSON
    if not json_path.is_file():
        return None
    artifact = json.loads(json_path.read_text(encoding="utf-8"))
    if csv_path and not _report_belongs_to(artifact, csv_path):
        return {"skipped": "报告来自另一批（source 对不上），未入库"}

    md_path = Path(out_dir) / REPORT_MD
    markdown = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
    llm = artifact.get("llm") or {}
    guard = artifact.get("guard") or {}
    return {"markdown": markdown, "artifact_json": json_path.read_text(encoding="utf-8"),
            "created_at": artifact.get("generated_at", ""),
            "llm_used": bool(llm.get("used")), "llm_model": llm.get("model", ""),
            "llm_reason": llm.get("reason", ""), "guard_ok": bool(guard.get("ok")),
            "guard_checked": int(guard.get("checked") or 0)}


def attach_report(db, batch_id, out_dir, csv_path=None):
    """把 out 目录里的 B2 产物挂到这批上，返回 (报告 id, 跳过原因)。"""
    report = _load_report(out_dir, csv_path)
    if report is None:
        return None, ""
    if "skipped" in report:
        return None, report["skipped"]
    return db.insert_report(batch_id=batch_id, **report), ""


def _ingest_core(db, samples, name, limits_path, source_csv="", image_dir=None,
                 out_dir=None, created_at=None, results_dir="", article="",
                 prune=True):
    """核心入库逻辑：samples 已是统一指标格式。返回摘要字典。

    samples 每条可选带 outer / inner / file_path 三个字段（工作台批量检测、
    复核改轮廓后保存时会带）。带了就把点集序列化进 outer_json/inner_json，
    file_path 覆盖默认的 _find_image 查图结果——这样后端重启后还能从 db
    把轮廓和原图路径捞回来复核。CSV 入口不带这三字段, 走默认空串, 不影响。

    results_dir 写进 batches.results_dir 列; 复核改轮廓保存时按它找回写
    PNG + labels 的位置。批量检测入库时传 out_dir 路径; 单图 / CSV 入库不传,
    默认空串表示无磁盘同步需求。
    """
    unit = metrics.unit_of(samples)
    snapshot = _limits_snapshot(limits_path, created_at or "")
    limits = metrics.load_limits(limits_path)
    judgement = metrics.apply_limits(samples, limits, unit)
    numbers = narrative.numbering(samples)

    # 合格项也标上"判它用的那个限值"；硬规则判过的项已带 limit, 不覆盖
    for sample in samples:
        for metric in sample["metrics"]:
            if metric["pass"] == metrics.PASS and not metric.get("rule"):
                limit, kind = _single_bound(limits, metric["name"])
                metric["limit"], metric["kind"] = limit, kind

    limits_id = db.insert_limits(**snapshot) if snapshot else None
    batch_id = db.upsert_batch(name=name, source_csv=source_csv, unit=unit,
                               limits_id=limits_id, note=created_at or "",
                               results_dir=results_dir, article=article)

    for index, sample in enumerate(samples):
        overlay = ""
        if out_dir:
            overlay_p = Path(out_dir) / OVERLAY_DIRNAME / ("%s.png" % sample["sample"])
            overlay = str(overlay_p) if overlay_p.is_file() else ""
        # 外/内轮廓点集 → JSON 串。None / 空 list → 空串, 不入库占地方。
        outer_pts = sample.get("outer")
        inner_pts = sample.get("inner")
        outer_json = json.dumps(outer_pts) if isinstance(outer_pts, list) and outer_pts else ""
        inner_json = json.dumps(inner_pts) if isinstance(inner_pts, list) and inner_pts else ""
        # file_path 优先用上游带的, 没有再回退到 image_dir 里按名找图
        image_path = sample.get("file_path") or _find_image(sample["sample"],
                                                            image_dir)
        sample_id = db.upsert_sample(
            batch_id=batch_id, name=sample["sample"], no=numbers[index],
            status=sample["status"],
            overlay_path=overlay,
            image_path=image_path,
            outer_json=outer_json, inner_json=inner_json,
            image_hash=sample.get("image_hash", ""))
        db.replace_metrics(sample_id, sample["metrics"])
    # prune 只对"全量重导"(整批 CSV 重灌)有意义——按本次完整名单清掉库里多余的样本。
    # 单样本入库(复核改轮廓后保存)绝不允许 prune: 否则会把同批次其它样本误删。
    if prune:
        db.prune_samples(batch_id, [sample["sample"] for sample in samples])

    report_id, report_skipped = (None, "")
    if out_dir:
        report_id, report_skipped = attach_report(db, batch_id, out_dir, source_csv or None)

    return {"batch_id": batch_id, "batch_name": name, "unit": unit,
            "samples": len(samples),
            "metrics": sum(len(sample["metrics"]) for sample in samples),
            "failed": sum(1 for sample in samples for metric in sample["metrics"]
                          if metric["pass"] == metrics.FAIL),
            "limits_id": limits_id,
            "limits_applied": judgement["applied"],
            "limits_reason": judgement["reason"],
            "report_id": report_id, "report_skipped": report_skipped}


def ingest_batch(db, batch_name=None, csv_path=None, out_dir=None,
                 limits_path=None, image_dir=None, created_at=None):
    """把一批灌进库（从 CSV），返回一份摘要。"""
    csv_path = Path(csv_path or (config.DATA_DIR / "result.csv"))
    if not csv_path.is_file():
        raise FileNotFoundError("找不到上游结果 %s，先跑 measure.py。" % csv_path)
    out_dir = Path(out_dir) if out_dir else csv_path.parent
    limits_path = Path(limits_path) if limits_path else config.LIMITS_PATH
    if image_dir is None:
        image_dir = config.DATA_DIR / "pred_vis"

    samples = metrics.from_result_csv(csv_path)
    name = batch_name or default_batch_name(csv_path)
    return _ingest_core(db, samples, name, limits_path,
                        source_csv=str(csv_path), image_dir=image_dir,
                        out_dir=out_dir, created_at=created_at)


def ingest_from_samples(db, samples, batch_name, limits_path=None,
                        image_dir=None, out_dir=None, source_csv="",
                        created_at=None, results_dir="", article="",
                        prune=True):
    """直接接工作台 measures 转成的样本列表入库。

    samples: [{"sample", "status", "metrics": [{name, value, unit, pass}]}]
    results_dir 透传给 upsert_batch 写进 batches.results_dir 列(复核回写用)。
    article 是端子型号: 非空时写进 batches.article 列(按型号选限值判定用)。
    prune=False 用于"只追加/更新单条样本"的入口(复核改轮廓后保存), 防止
    把同批次其它样本误删; 全量重导场景保持默认 True。
    """
    limits_path = Path(limits_path) if limits_path else config.LIMITS_PATH
    name = batch_name or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return _ingest_core(db, samples, name, limits_path,
                        source_csv=source_csv, image_dir=image_dir,
                        out_dir=out_dir, created_at=created_at,
                        results_dir=results_dir, article=article, prune=prune)

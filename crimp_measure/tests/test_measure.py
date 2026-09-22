# -*- coding: utf-8 -*-
import csv
import json

import config
import measure


def test_run_labelme_subset(tmp_path):
    # 只取前 3 个标注跑，避免测试太慢
    files = sorted(config.LABELME_DIR.glob("*.json"))[:3]
    assert len(files) == 3

    rows = measure.run(
        input_paths=files,
        fmt="labelme",
        out_dir=tmp_path,
        image_dir=config.IMAGE_DIR,
        draw=True,
    )

    assert len(rows) == 3
    for row in rows:
        assert row["status"] == "ok"
        assert row["cwm_px"] > row["ch_px"] > 0
        assert row["cwm_mm"] == "" and row["ch_mm"] == ""   # scale 为 None 必须留空
        assert row["fill_ratio"] >= 1.0
    assert (tmp_path / "result.csv").exists()
    assert len(list((tmp_path / "overlay").glob("*.png"))) == 3


def test_run_with_scale_fills_mm(tmp_path):
    files = sorted(config.LABELME_DIR.glob("*.json"))[:1]
    rows = measure.run(input_paths=files, fmt="labelme", out_dir=tmp_path,
                       image_dir=None, draw=False, scale=0.01)
    assert rows[0]["cwm_mm"] == round(rows[0]["cwm_px"] * 0.01, 3)
    assert rows[0]["ch_mm"] == round(rows[0]["ch_px"] * 0.01, 3)


def test_run_records_missing_crimp_border(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({
        "shapes": [{"label": config.STRANDS_LABEL, "points": [[0, 0], [1, 0], [1, 1]]}],
        "imageWidth": 10, "imageHeight": 10,
    }), encoding="utf-8")

    rows = measure.run(input_paths=[bad], fmt="labelme", out_dir=tmp_path,
                       image_dir=None, draw=False, scale=None)
    assert rows[0]["status"] == "missing_crimp_border"
    assert rows[0]["cwm_px"] == ""


def test_run_does_not_abort_on_bad_sample(tmp_path):
    good = sorted(config.LABELME_DIR.glob("*.json"))[0]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({
        "shapes": [{"label": config.STRANDS_LABEL, "points": [[0, 0], [1, 0], [1, 1]]}],
        "imageWidth": 10, "imageHeight": 10,
    }), encoding="utf-8")

    rows = measure.run(input_paths=[bad, good], fmt="labelme", out_dir=tmp_path,
                       image_dir=None, draw=False, scale=None)
    assert len(rows) == 2
    assert rows[0]["status"] == "missing_crimp_border"
    assert rows[1]["status"] == "ok"


def test_run_records_no_overlay_image(tmp_path):
    good = sorted(config.LABELME_DIR.glob("*.json"))[0]
    rows = measure.run(input_paths=[good], fmt="labelme", out_dir=tmp_path,
                       image_dir=tmp_path, draw=True, scale=None)
    # 测量成功但没有底图 -> 数值照常输出，status 记 no_overlay_image
    assert rows[0]["status"] == "no_overlay_image"
    assert rows[0]["cwm_px"] > 0


def test_run_survives_overlay_write_failure(tmp_path, monkeypatch):
    """核对图写不进去（磁盘/杀毒/资源管理器占用）不能拖垮整批。

    实机踩过：Windows 上 out/overlay 被资源管理器生成缩略图占用时，
    img.save 抛 OSError(22)，当时整个批处理直接崩了，CSV 一行都没写出来。
    """
    files = sorted(config.LABELME_DIR.glob("*.json"))[:2]

    def boom(*args, **kwargs):
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(measure.overlay, "draw_overlay", boom)
    rows = measure.run(input_paths=files, fmt="labelme", out_dir=tmp_path,
                       image_dir=config.IMAGE_DIR, draw=True, scale=None)

    assert [r["status"] for r in rows] == ["overlay_write_failed"] * 2
    assert all(r["cwm_px"] > 0 for r in rows), "测量值要照常输出，只是图没画成"
    assert (tmp_path / "result.csv").exists(), "整批跑完必须留下 CSV"


def test_csv_written_matches_rows(tmp_path):
    files = sorted(config.LABELME_DIR.glob("*.json"))[:2]
    rows = measure.run(input_paths=files, fmt="labelme", out_dir=tmp_path,
                       image_dir=None, draw=False, scale=None)
    with (tmp_path / "result.csv").open(encoding="utf-8-sig", newline="") as f:
        written = list(csv.DictReader(f))
    assert len(written) == len(rows)
    assert written[0]["sample"] == rows[0]["sample"]

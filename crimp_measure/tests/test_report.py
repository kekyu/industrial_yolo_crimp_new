# -*- coding: utf-8 -*-
import csv

import report


def make_row(**over):
    row = {
        "sample": "a", "cwm_px": 340.12, "ch_px": 223.45,
        "cwm_mm": "", "ch_mm": "",
        "angle_deg": -11.3, "fill_ratio": 1.234,
        "n_points": 172, "status": "ok",
    }
    row.update(over)
    return row


def test_write_csv_header_and_encoding(tmp_path):
    p = tmp_path / "result.csv"
    report.write_csv([make_row()], p)
    raw = p.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "CSV 必须是 utf-8-sig，否则 Excel 打开乱码"


def test_write_csv_columns_in_order(tmp_path):
    p = tmp_path / "result.csv"
    report.write_csv([make_row()], p)
    with p.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    assert header == report.FIELDS
    assert header == ["sample", "cwm_px", "ch_px", "cwm_mm", "ch_mm",
                      "angle_deg", "fill_ratio", "n_points", "status"]


def test_write_csv_blank_mm_when_no_scale(tmp_path):
    p = tmp_path / "result.csv"
    report.write_csv([make_row()], p)
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["cwm_mm"] == ""       # 没有标定就必须留空，不能写 0
    assert rows[0]["ch_mm"] == ""


def test_write_csv_failed_row(tmp_path):
    p = tmp_path / "result.csv"
    report.write_csv([make_row(cwm_px="", ch_px="", angle_deg="",
                               fill_ratio="", n_points="",
                               status="missing_crimp_border")], p)
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["status"] == "missing_crimp_border"
    assert rows[0]["cwm_px"] == ""


def test_write_csv_creates_parent_dir(tmp_path):
    p = tmp_path / "deep" / "nested" / "result.csv"
    report.write_csv([make_row()], p)
    assert p.exists()

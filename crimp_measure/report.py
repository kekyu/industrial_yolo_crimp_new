# -*- coding: utf-8 -*-
"""把测量结果写成 CSV。只负责文件输出，不做计算。"""
import csv
from pathlib import Path

FIELDS = ["sample", "cwm_px", "ch_px", "cwm_mm", "ch_mm",
          "angle_deg", "fill_ratio", "n_points", "status"]


def write_csv(rows, path):
    """写 CSV。rows 是 dict 列表，缺失的列自动留空。

    编码固定为 utf-8-sig（带 BOM），保证 Excel 直接双击不乱码。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k, ""))
                             for k in FIELDS})

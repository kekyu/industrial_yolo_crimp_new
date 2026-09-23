# -*- coding: utf-8 -*-
"""临时: A3 统一测量在 pred_download/val 真值上的数值总表(用完即删)

用法: python _a3_validate.py
输出: 每样本一行 Ch/Cw/αw/La(像素), 供与 debug 图逐张比对(M1 验收)。
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "crimp_measure"))
sys.path.insert(0, str(ROOT / "supporting_angle" / "src"))

import measure_full
from data_loader import load_contours

VAL_LABELME = ROOT / "pred_download" / "val" / "labelme"


def main():
    warnings.simplefilter("ignore")
    print(f"{'样本':<32} {'Ch_px':>8} {'Cw_px':>8} {'αw°':>8} {'La_px':>8}  备注")
    n_ok = n_none_aw = n_err = 0
    chs, cws, aws, las = [], [], [], []
    for jp in sorted(VAL_LABELME.glob("*.json")):
        try:
            outer, inner = load_contours(jp)
            m = measure_full.measure_all(outer, inner)
        except Exception as exc:   # 标注缺轮廓等
            print(f"{jp.stem:<32} {'-':>8} {'-':>8} {'-':>8} {'-':>8}  ERR {exc}")
            n_err += 1
            continue
        vals = {r["name"]: r["value"] for r in m}
        note = ""
        if vals["αw"] is None:
            note = "αw/La N/A"
            n_none_aw += 1
        else:
            n_ok += 1
            chs.append(vals["Ch"]); cws.append(vals["Cw"])
            aws.append(vals["αw"]); las.append(vals["La"])
        print(f"{jp.stem:<32} {vals['Ch']!s:>8} {vals['Cw']!s:>8} "
              f"{vals['αw']!s:>8} {vals['La']!s:>8}  {note}")

    print(f"\n共 {n_ok + n_none_aw + n_err} 张 | 四值齐全 {n_ok} | αw N/A {n_none_aw} | 出错 {n_err}")
    if chs:
        for name, xs in [("Ch_px", chs), ("Cw_px", cws), ("αw°", aws), ("La_px", las)]:
            print(f"{name}: min {min(xs):.2f} / 中位 {np.median(xs):.2f} / max {max(xs):.2f}")


if __name__ == "__main__":
    main()

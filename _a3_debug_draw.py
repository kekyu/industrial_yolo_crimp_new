# -*- coding: utf-8 -*-
"""临时: 给 pred_download/val 生成 A3 核对图(Ch/Cw 线 + P3/P4 支撑角线), 用完即删

输出: pred_download/val/debug_a3/<样本名>.png
"""
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "crimp_measure"))
sys.path.insert(0, str(ROOT / "supporting_angle" / "src"))

import geometry
import overlay
import measure_full
from data_loader import load_contours

VAL = ROOT / "pred_download" / "val"
OUT = VAL / "debug_a3"
AW_COLOR = (255, 60, 60)      # P3P4 连线 + 两点
FONT = overlay._load_font()


def draw_aw(img, rows, name):
    draw = ImageDraw.Draw(img)
    vals = {r["name"]: r for r in rows}
    aw, la = vals["αw"], vals["La"]
    if aw["value"] is None:
        draw.text((12, 100), "αw / La  N/A (无凹腔?)", fill=(255, 255, 255),
                  font=FONT, stroke_width=3, stroke_fill=(0, 0, 0))
        return
    p3, p4 = aw["line"]
    draw.line([tuple(p3), tuple(p4)], fill=AW_COLOR, width=4)
    for p in (p3, p4):
        x, y = p
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=AW_COLOR, outline=(0, 0, 0), width=2)
    draw.text((12, 100), f"αw {aw['value']:.2f}°   La {la['value']:.1f} px",
              fill=AW_COLOR, font=FONT, stroke_width=3, stroke_fill=(0, 0, 0))


def main():
    warnings.simplefilter("ignore")
    OUT.mkdir(exist_ok=True)
    n = 0
    for jp in sorted((VAL / "labelme").glob("*.json")):
        photo = VAL / "pred_vis" / (jp.stem + ".jpg")
        if not photo.exists():
            print(f"[SKIP] 无照片: {jp.stem}")
            continue
        try:
            outer, inner = load_contours(jp)
            result = geometry.measure_ch_cwm(outer)
            rows = measure_full.measure_all(outer, inner)
        except Exception as exc:
            print(f"[ERR] {jp.stem}: {exc}")
            continue
        out_png = OUT / (jp.stem + ".png")
        overlay.draw_overlay(photo, result, out_png, label=jp.stem)
        img = Image.open(out_png)
        draw_aw(img, rows, jp.stem)
        img.save(out_png)
        n += 1
    print(f"已生成 {n} 张核对图 -> {OUT}")


if __name__ == "__main__":
    main()

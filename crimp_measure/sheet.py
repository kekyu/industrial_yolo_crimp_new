# -*- coding: utf-8 -*-
"""把全部样本的核对图裁出矩形区域拼成一张总览图，便于一眼扫完整批。

用法：
    python measure.py        # 先出核对图
    python sheet.py          # 再拼总览图
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config

COLS = 11
CELL_W = 200
CELL_H = 216
BG_COLOR = (24, 24, 28)
GRID_COLOR = (70, 70, 78)

# 和 overlay.py 保持一致；裁切时靠这个颜色定位矩形像素包围盒
RECT_COLOR = (0, 220, 255)
# 裁切窗口比矩形包围盒放宽的比例，留点余量让画面不憋
CROP_MARGIN = 1.2

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
]


def _load_fonts():
    for path in FONT_CANDIDATES:
        try:
            return (ImageFont.truetype(path, 14),
                    ImageFont.truetype(path, 12))
        except OSError:
            continue
    return ImageFont.load_default(), ImageFont.load_default()


def _rect_bounds(img):
    """找出核对图里青色矩形框的像素包围盒。返回 (x0, y0, x1, y1) 或 None。"""
    arr = np.asarray(img.convert("RGB"))
    # 青色 (0,220,255)：R 低、G 高、B 高。必须排除左上角白色文字和橙黄色的 CH 线。
    mask = (arr[:, :, 0] < 100) & (arr[:, :, 1] > 150) & (arr[:, :, 2] > 200)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _crop_cell(img, size):
    """把核对图裁成一块方形小图：以矩形包围盒为中心，四周留余量。"""
    w, h = size
    bounds = _rect_bounds(img)
    if bounds is None:
        return img.resize((w, h), Image.LANCZOS)

    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half = max(x1 - x0, y1 - y0) / 2.0 * CROP_MARGIN

    # 必须钳到画面内：crop 越界会被 PIL 补成黑边，样本贴着边缘时尤其明显。
    # 钳制后裁切块不再是正方形，resize 会有轻微拉伸，可接受。
    box = (max(0, int(cx - half)), max(0, int(cy - half)),
           min(img.width, int(cx + half)), min(img.height, int(cy + half)))
    return img.crop(box).resize((w, w - 16), Image.LANCZOS)


def build_sheet(rows, overlay_dir, cols=COLS, cell=(CELL_W, CELL_H)):
    """把 rows 对应的核对图拼成总览图。缺图的格子留空，不影响对齐。"""
    overlay_dir = Path(overlay_dir)
    w, h = cell
    n_rows = max(1, -(-len(rows) // cols))
    sheet = Image.new("RGB", (cols * w, n_rows * h), BG_COLOR)
    draw = ImageDraw.Draw(sheet)
    font, font_small = _load_fonts()

    for i, row in enumerate(rows):
        c, r = i % cols, i // cols
        ox, oy = c * w, r * h

        png = overlay_dir / (row["sample"] + ".png")
        if png.exists():
            cell_img = _crop_cell(Image.open(png).convert("RGB"), cell)
            sheet.paste(cell_img, (ox, oy))

        draw.rectangle([ox, oy, ox + w - 1, oy + h - 1], outline=GRID_COLOR)
        draw.text((ox + 4, oy + w - 12), "#%02d" % (i + 1),
                  fill=(255, 220, 0), font=font)
        draw.text((ox + 44, oy + w - 12), "CH %s" % row.get("ch_px", ""),
                  fill=(255, 170, 0), font=font)
        draw.text((ox + 4, oy + w + 2),
                  "CWM %s  ang %s" % (row.get("cwm_px", ""),
                                      row.get("angle_deg", "")),
                  fill=(255, 130, 255), font=font_small)

    return sheet


def write_index(rows, path):
    """写序号到样本名的对照表，配合总览图上的 #NN 使用。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            f.write("#%02d  %-46s CWM %8s  CH %8s  ang %7s  fill %s\n" % (
                i + 1, row["sample"], row.get("cwm_px", ""), row.get("ch_px", ""),
                row.get("angle_deg", ""), row.get("fill_ratio", "")))
    return path


def main(argv=None):
    result_csv = config.OUT_DIR / "result.csv"
    if not result_csv.exists():
        print("找不到 %s，先跑 measure.py。" % result_csv, file=sys.stderr)
        return 1

    with result_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] != ""]
    rows.sort(key=lambda r: r["sample"])

    sheet = build_sheet(rows, config.OUT_DIR / "overlay")
    sheet_path = config.OUT_DIR / "sheet.png"
    sheet.save(sheet_path)
    print("总览图: %s  (%dx%d, %d 格)" % (sheet_path, sheet.width, sheet.height,
                                          len(rows)))

    index_path = write_index(rows, config.OUT_DIR / "sheet_index.txt")
    print("序号对照: %s" % index_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

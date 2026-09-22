# -*- coding: utf-8 -*-
"""在底图上叠加外接矩形和 CH/CWM 测量线，用于人工核对。"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RECT_COLOR = (0, 220, 255)
CWM_COLOR = (255, 0, 255)
# CH 线用暖色 + 深色描边。底图（pred_vis）上有两块掩膜：crimp border 是绿色
# （主通道 G），copper strands 是橙褐色（主通道 R）。没有任何单一颜色能同时避开
# 这两块——绿色线撞前者，橙色线撞后者——所以靠描边给出边界。
CH_COLOR = (255, 170, 0)
CH_CASING_COLOR = (0, 0, 0)
CH_CASING_EXTRA = 4
TEXT_COLOR = (255, 255, 255)

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
]
FONT_SIZE = 22


def _load_font():
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, FONT_SIZE)
        except OSError:
            continue
    return ImageFont.load_default()


def _line(draw, seg, color, width):
    draw.line([tuple(seg[0]), tuple(seg[1])], fill=color, width=width)


def draw_overlay(image_path, result, out_path, label=""):
    """把测量结果画到底图上并保存。

    参数：
      image_path 底图路径
      result     geometry.MeasureResult
      out_path   输出 png 路径
      label      左上角显示的样本名
    返回：out_path
    """
    image_path = Path(image_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    corners = result.rect.corners
    draw.line([tuple(p) for p in corners] + [tuple(corners[0])],
              fill=RECT_COLOR, width=3)
    _line(draw, result.rect.cwm_line, CWM_COLOR, 3)
    # 描边先画、比线芯宽，这样线芯画上去后两侧各留出约 2 px 的深色边界
    _line(draw, result.rect.ch_line, CH_CASING_COLOR, 3 + CH_CASING_EXTRA)
    _line(draw, result.rect.ch_line, CH_COLOR, 3)

    font = _load_font()
    lines = [label,
             "CWM %.1f px" % result.cwm,
             "CH %.1f px" % result.ch]
    for i, text in enumerate(lines):
        draw.text((12, 10 + i * 26), text, fill=TEXT_COLOR, font=font,
                  stroke_width=3, stroke_fill=(0, 0, 0))

    img.save(out_path)
    return out_path

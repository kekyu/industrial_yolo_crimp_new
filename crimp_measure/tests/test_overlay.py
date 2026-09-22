# -*- coding: utf-8 -*-
import numpy as np
from PIL import Image
import pytest

import geometry
import overlay


def rect_points(w, h, angle_deg=0.0):
    pts = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return pts @ rot.T


def make_image(path, size=(300, 200)):
    Image.new("RGB", size, (40, 40, 40)).save(path)
    return path


def test_draw_overlay_writes_image_with_same_size(tmp_path):
    src = make_image(tmp_path / "in.jpg", (300, 200))
    result = geometry.measure_ch_cwm(rect_points(100, 60) + 80)
    out = tmp_path / "out.png"
    overlay.draw_overlay(src, result, out, label="sample_a")
    assert out.exists()
    assert Image.open(out).size == (300, 200)


def test_draw_overlay_returns_out_path(tmp_path):
    src = make_image(tmp_path / "in.jpg")
    result = geometry.measure_ch_cwm(rect_points(100, 60) + 80)
    out = tmp_path / "out.png"
    returned = overlay.draw_overlay(src, result, out, label="s")
    assert returned == out


def test_draw_overlay_changes_pixels_inside_rect(tmp_path):
    src = make_image(tmp_path / "in.jpg", (300, 200))
    result = geometry.measure_ch_cwm(rect_points(100, 60) + 80)
    out = tmp_path / "out.png"
    overlay.draw_overlay(src, result, out, label="s")
    before = np.asarray(Image.open(src).convert("RGB"))
    after = np.asarray(Image.open(out).convert("RGB"))
    assert not np.array_equal(before, after), "核对图上必须画出了东西"


def test_draw_overlay_creates_parent_dir(tmp_path):
    src = make_image(tmp_path / "in.jpg")
    result = geometry.measure_ch_cwm(rect_points(100, 60) + 80)
    out = tmp_path / "deep" / "out.png"
    overlay.draw_overlay(src, result, out, label="s")
    assert out.exists()


# --- 配色约束 -----------------------------------------------------------
# 底图是 pred_vis 输出，上面有两块掩膜：crimp border 是绿色（主通道 G），
# copper strands 是橙褐色（主通道 R）。实测中位 RGB 分别是 (118,203,42) 和 (176,113,5)。
# 没有任何单一颜色能同时避开这两块，所以 CH 线除了选暖色，还必须带深色描边。

def _luminance(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def test_ch_line_color_is_not_green():
    """CH 线不能偏绿，否则和 crimp border 掩膜糊在一起，核对时看不见。"""
    r, g, b = overlay.CH_COLOR
    assert g <= max(r, b), "CH 线偏绿，会和 crimp border 掩膜撞色"


def test_ch_line_color_is_not_copper():
    """CH 线也不能是铜丝掩膜那种橙褐色（低亮度、主通道 R）。"""
    assert _luminance(overlay.CH_COLOR) > _luminance((176, 113, 5)) + 40


def test_ch_line_has_dark_casing():
    """CH 线带深色描边，保证在铜丝掩膜等橙褐色底上也有边界。"""
    assert _luminance(overlay.CH_CASING_COLOR) < 60


def test_casing_is_drawn_under_ch_line(tmp_path):
    """描边必须比线芯宽且先画——否则被线芯完全盖住，等于没描边。"""
    src = make_image(tmp_path / "in.jpg", (300, 200))
    result = geometry.measure_ch_cwm(rect_points(120, 70) + 90)
    out = tmp_path / "out.png"
    overlay.draw_overlay(src, result, out, label="s")

    img = np.asarray(Image.open(out).convert("RGB"))
    seg = [np.asarray(p, float) for p in result.rect.ch_line]
    # 取 1/4 处采样：中点是 CH 线和 CWM 线的交叉点，会被品红污染
    base = seg[0] + (seg[1] - seg[0]) * 0.25
    # 沿线芯往外挪几个像素，应该能找到描边色而不是底图色
    d = (seg[1] - seg[0]) / np.linalg.norm(seg[1] - seg[0])
    n = np.array([-d[1], d[0]])
    band = [img[int(round((base + n * k)[1])), int(round((base + n * k)[0]))]
            for k in range(-5, 6)]
    lum = [_luminance(p) for p in band]
    assert min(lum) < 60, "CH 线两侧找不到深色描边，band=%s" % band

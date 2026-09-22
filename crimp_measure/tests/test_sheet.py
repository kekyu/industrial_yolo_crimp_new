# -*- coding: utf-8 -*-
import numpy as np
from PIL import Image, ImageDraw

import sheet


def _fake_overlay(path, size=(300, 200)):
    """造一张带青色矩形框的假核对图，形状和 overlay.draw_overlay 的输出一致。"""
    img = Image.new("RGB", size, (40, 40, 40))
    ImageDraw.Draw(img).rectangle([60, 50, 240, 150],
                                  outline=sheet.RECT_COLOR, width=3)
    img.save(path)
    return path


def _rows(*names):
    return [{"sample": n, "ch_px": "10.0", "cwm_px": "20.0",
             "angle_deg": "0.0", "fill_ratio": "1.0"} for n in names]


def test_build_sheet_grid_size(tmp_path):
    ov = tmp_path / "overlay"
    ov.mkdir()
    for i in range(3):
        _fake_overlay(ov / ("s%d.png" % i))
    img = sheet.build_sheet(_rows("s0", "s1", "s2"), ov, cols=2, cell=(200, 216))
    assert img.size == (2 * 200, 2 * 216)   # 3 格排成 2 列 → 占 2 行


def test_build_sheet_single_row_when_fits(tmp_path):
    ov = tmp_path / "overlay"
    ov.mkdir()
    for i in range(4):
        _fake_overlay(ov / ("s%d.png" % i))
    img = sheet.build_sheet(_rows("s0", "s1", "s2", "s3"), ov, cols=4, cell=(200, 216))
    assert img.size == (4 * 200, 1 * 216)


def test_build_sheet_blank_cell_when_overlay_missing(tmp_path):
    """缺核对图不能崩，留空格保持网格对齐。"""
    ov = tmp_path / "overlay"
    ov.mkdir()
    img = sheet.build_sheet(_rows("ghost"), ov, cols=1, cell=(200, 216))
    assert img.size == (200, 216)


def test_build_sheet_crops_to_rect_not_whole_image(tmp_path):
    """裁切要贴着矩形走：裁完矩形应该占满格子宽度的大部分。"""
    ov = tmp_path / "overlay"
    ov.mkdir()
    _fake_overlay(ov / "s.png", (400, 400))
    img = sheet.build_sheet(_rows("s"), ov, cols=1, cell=(200, 216)).convert("RGB")

    arr = np.asarray(img)
    cyan = (arr[:, :, 0] < 100) & (arr[:, :, 1] > 150) & (arr[:, :, 2] > 200)
    ys, xs = np.nonzero(cyan)
    assert len(xs) > 0, "裁完图里找不到矩形框"
    assert (xs.max() - xs.min()) > 0.7 * 200, "裁切没贴住矩形，矩形在格子里太小"


def test_crop_clamps_to_image_bounds(tmp_path):
    """矩形贴近画面边缘时，裁切窗口不得越界——越界会被 PIP 补黑边。"""
    ov = tmp_path / "overlay"
    ov.mkdir()
    # 矩形贴着上边缘，裁切窗口必然向上越界
    img = Image.new("RGB", (400, 400), (40, 40, 40))
    ImageDraw.Draw(img).rectangle([60, 5, 240, 105],
                                  outline=sheet.RECT_COLOR, width=3)
    img.save(ov / "s.png")

    out = sheet.build_sheet(_rows("s"), ov, cols=1, cell=(200, 216)).convert("RGB")
    arr = np.asarray(out)
    assert not (arr == 0).all(axis=2).any(), "裁切越界补出了黑边"


def test_write_index_lists_number_and_sample(tmp_path):
    path = tmp_path / "index.txt"
    sheet.write_index(_rows("abc", "def"), path)
    text = path.read_text(encoding="utf-8")
    assert "#01" in text and "abc" in text
    assert "#02" in text and "def" in text


def test_write_index_uses_cwm_header(tmp_path):
    """列名是 CWM 不是 CW——本工具口径固定为可测量压接宽度。"""
    path = tmp_path / "index.txt"
    sheet.write_index(_rows("abc"), path)
    assert "CWM" in path.read_text(encoding="utf-8")

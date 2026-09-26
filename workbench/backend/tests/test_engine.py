# -*- coding: utf-8 -*-
import numpy as np

import engine
from fakes import FakeModel, FakeResult


def rect_points(w, h, dx=0, dy=0):
    """合成矩形轮廓(逆时针 4 点, 可平移)。"""
    return np.array([[dx, dy], [dx + w, dy], [dx + w, dy + h], [dx, dy + h]], dtype=float)


def make_jpg_bytes(size=(200, 120)):
    from io import BytesIO
    from PIL import Image
    buf = BytesIO()
    Image.new('RGB', size, (40, 40, 40)).save(buf, format='JPEG')
    return buf.getvalue()


def test_run_detection_returns_objs():
    outer = rect_points(100, 40, 10, 10)
    inner = rect_points(50, 20, 35, 20)
    model = FakeModel(FakeResult([outer, inner], [1, 0], [0.9, 0.8]))
    objs = engine.run_detection(model, make_jpg_bytes(), imgsz=640)
    assert len(objs) == 2
    assert objs[0]['cls'] == 1 and objs[1]['cls'] == 0


def test_run_detection_no_masks():
    model = FakeModel(FakeResult([], [], []))
    assert engine.run_detection(model, make_jpg_bytes(), imgsz=640) == []


def test_pick_contours_picks_largest_per_class():
    big = rect_points(100, 40)
    small = rect_points(30, 10, 5, 5)     # 同类别的小框应被丢弃
    inner = rect_points(50, 20, 20, 10)
    objs = [{'poly': big, 'cls': 1, 'conf': 0.9},
            {'poly': small, 'cls': 1, 'conf': 0.8},
            {'poly': inner, 'cls': 0, 'conf': 0.7}]
    outer, inn = engine.pick_contours(objs)
    assert outer is big and inn is inner


def test_pick_contours_drops_degenerate_polys():
    objs = [{'poly': np.array([[0, 0], [1, 1]]), 'cls': 1, 'conf': 0.9}]
    outer, inner = engine.pick_contours(objs)
    assert outer is None and inner is None

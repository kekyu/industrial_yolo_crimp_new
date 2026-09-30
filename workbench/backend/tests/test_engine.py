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


def test_analyze_file_ok():
    outer = rect_points(100, 40, 10, 10)
    inner = rect_points(50, 20, 35, 20)
    model = FakeModel(FakeResult([outer, inner], [1, 0], [0.9, 0.8]))
    res = engine.analyze_file(model, make_jpg_bytes(), '测试样本.jpg', imgsz=640)
    assert res['status'] == 'ok'
    assert res['sample'] == '测试样本'
    assert res['image'].startswith('data:image/png;base64,')
    assert [m['name'] for m in res['measures']] == ['Ch', 'Cw', 'αw', 'La', 'Bt']
    ch = res['measures'][0]['value']
    cw = res['measures'][1]['value']
    assert ch > 0 and cw > ch
    assert res['measures'][0]['pass'] is None
    assert res['measures'][0]['line'] is not None
    assert set(res['time_cost']) == {'detect_s', 'measure_s'}
    assert res['error'] is None
    # 合成夹具: 基部壁厚 10px → 0.02 mm/px, Ch=40px→0.8mm; 每张图独立标定
    assert res['calibration'] == {'bt_px': 10.0, 'mm_per_pixel': 0.02,
                                  'base_mm': 0.2}
    assert res['measures'][4]['name'] == 'Bt'
    assert res['measures'][4]['value'] == 0.2


def test_analyze_file_no_detection():
    model = FakeModel(FakeResult([], [], []))
    jpg = make_jpg_bytes()
    res = engine.analyze_file(model, jpg, 'x.jpg', imgsz=640)
    assert res['status'] == 'no_detection'
    assert res['measures'] == []
    assert res['image'].startswith('data:image/jpeg;base64,')


def test_analyze_file_partial_without_inner():
    outer = rect_points(100, 40, 10, 10)
    model = FakeModel(FakeResult([outer], [1], [0.9]))
    res = engine.analyze_file(model, make_jpg_bytes(), 'x.jpg', imgsz=640)
    assert res['status'] == 'partial'
    assert res['measures'][0]['value'] > 0      # Ch 有值(像素)
    assert res['measures'][2]['value'] is None  # αw 无内轮廓
    assert res['calibration'] is None           # 无内轮廓 → 无法 BT 标定
    assert res['measures'][4]['name'] == 'Bt'
    assert res['measures'][4]['value'] is None


def test_analyze_file_geometry_error():
    collinear = np.array([[0, 0], [10, 0], [20, 0], [30, 0], [40, 0]], dtype=float)
    model = FakeModel(FakeResult([collinear], [1], [0.9]))
    res = engine.analyze_file(model, make_jpg_bytes(), 'x.jpg', imgsz=640)
    assert res['status'] == 'geometry_error'
    assert res['error'] == 'degenerate_hull'
    assert res['measures'] == []


def test_analyze_file_returns_contours_for_editing():
    """前端轮廓编辑需要多边形本身: analyze 结果要回传 outer/inner 点列表。"""
    outer = rect_points(100, 40, 10, 10)
    inner = rect_points(50, 20, 35, 20)
    model = FakeModel(FakeResult([outer, inner], [1, 0], [0.9, 0.8]))
    res = engine.analyze_file(model, make_jpg_bytes(), 'x.jpg', imgsz=640)
    assert res['outer'] == [[10.0, 10.0], [110.0, 10.0], [110.0, 50.0], [10.0, 50.0]]
    assert res['inner'] == [[35.0, 20.0], [85.0, 20.0], [85.0, 40.0], [35.0, 40.0]]


def test_analyze_file_no_detection_contours_none():
    model = FakeModel(FakeResult([], [], []))
    res = engine.analyze_file(model, make_jpg_bytes(), 'x.jpg', imgsz=640)
    assert res['outer'] is None and res['inner'] is None


def test_remeasure_ok():
    """编辑后重测: 纯几何+画图, 无推理; 返回与 analyze 同构。"""
    outer = rect_points(100, 40, 10, 10)
    inner = rect_points(50, 20, 35, 20)
    res = engine.remeasure(outer, inner, make_jpg_bytes(), 'x.jpg')
    assert res['status'] == 'ok'
    assert res['image'].startswith('data:image/png;base64,')
    assert [m['name'] for m in res['measures']] == ['Ch', 'Cw', 'αw', 'La', 'Bt']
    assert res['measures'][0]['value'] > 0 and res['measures'][1]['value'] > res['measures'][0]['value']
    assert set(res['time_cost']) == {'detect_s', 'measure_s'}
    assert res['error'] is None
    assert res['outer'] == outer.tolist() and res['inner'] == inner.tolist()
    assert res['calibration']['mm_per_pixel'] == 0.02


def test_remeasure_partial():
    outer = rect_points(100, 40, 10, 10)
    res = engine.remeasure(outer, None, make_jpg_bytes(), 'x.jpg')
    assert res['status'] == 'partial'
    assert res['measures'][0]['value'] > 0      # Ch 有值(像素)
    assert res['measures'][2]['value'] is None  # αw 无内轮廓
    assert res['calibration'] is None
    assert res['outer'] == outer.tolist() and res['inner'] is None


def test_remeasure_geometry_error():
    collinear = np.array([[0, 0], [10, 0], [20, 0], [30, 0], [40, 0]], dtype=float)
    res = engine.remeasure(collinear, None, make_jpg_bytes(), 'x.jpg')
    assert res['status'] == 'geometry_error'
    assert res['error'] == 'degenerate_hull'
    assert res['measures'] == []

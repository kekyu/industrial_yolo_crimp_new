# -*- coding: utf-8 -*-
import numpy as np
import pytest

import geometry


def test_convex_hull_drops_interior_points():
    # 正方形 + 一个内部点，凸包应该只剩 4 个顶点
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [5.0, 5.0]])
    hull = geometry.convex_hull(pts)
    assert len(hull) == 4


def test_convex_hull_of_collinear_points_raises():
    pts = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    with pytest.raises(ValueError):
        geometry.convex_hull(pts)


def test_convex_hull_rejects_too_few_points():
    with pytest.raises(ValueError):
        geometry.convex_hull(np.array([[0.0, 0.0], [1.0, 1.0]]))


def rect_points(w, h, angle_deg=0.0):
    """生成一个 w x h 矩形的 4 个顶点，可整体旋转。"""
    pts = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return pts @ rot.T


def test_min_area_rect_axis_aligned():
    rect = geometry.min_area_rect(geometry.convex_hull(rect_points(100, 60)))
    assert rect.long_side == pytest.approx(100, rel=1e-6)
    assert rect.short_side == pytest.approx(60, rel=1e-6)


def test_min_area_rect_is_rotation_invariant():
    # 旋转不变性是这个口径存在的理由，容差取到 1e-6 而不是规格里的 0.5%
    base = geometry.min_area_rect(geometry.convex_hull(rect_points(100, 60)))
    for ang in (30.0, 75.0, -42.0, 137.0):
        rect = geometry.min_area_rect(geometry.convex_hull(rect_points(100, 60, ang)))
        assert rect.long_side == pytest.approx(base.long_side, rel=1e-6)
        assert rect.short_side == pytest.approx(base.short_side, rel=1e-6)


def test_min_area_rect_square():
    rect = geometry.min_area_rect(geometry.convex_hull(rect_points(80, 80)))
    assert rect.long_side == pytest.approx(80, rel=1e-6)
    assert rect.short_side == pytest.approx(80, rel=1e-6)


def test_min_area_rect_angle_of_long_side():
    # 长边水平时 angle_deg 应为 0
    rect = geometry.min_area_rect(geometry.convex_hull(rect_points(100, 60)))
    assert rect.angle_deg == pytest.approx(0.0, abs=1e-6)


def test_measurement_lines_span_the_right_sides():
    rect = geometry.min_area_rect(geometry.convex_hull(rect_points(100, 60)))
    cwm_len = float(np.hypot(*(rect.cwm_line[1] - rect.cwm_line[0])))
    ch_len = float(np.hypot(*(rect.ch_line[1] - rect.ch_line[0])))
    assert cwm_len == pytest.approx(100, rel=1e-6)
    assert ch_len == pytest.approx(60, rel=1e-6)
    # 两条测量线必须互相垂直
    v1 = rect.cwm_line[1] - rect.cwm_line[0]
    v2 = rect.ch_line[1] - rect.ch_line[0]
    assert float(v1 @ v2) == pytest.approx(0.0, abs=1e-6)


def two_lobe_points():
    """两个半径不同的凸耳拼成的截面，模拟真实压接件。

    半径不同是为了让最小外接矩形的长轴和"两凸耳圆心连线"不重合，
    这样长轴方向的两个切点会落在不同高度上——中心线画法看不出这个差别。
    """
    ts = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    left = np.column_stack([40 * np.cos(ts), 40 * np.sin(ts)])
    right = np.column_stack([220 + 60 * np.cos(ts), 20 + 60 * np.sin(ts)])
    return np.vstack([left, right])


def axis_of(rect, long=True):
    """返回 (矩形中心, 指定方向单位向量, 该方向边长)。"""
    c = rect.corners
    e1, e2 = c[1] - c[0], c[3] - c[0]        # 两条相邻边，长度分别是 w 和 h
    long_d, short_d = (e1, e2) if np.hypot(*e1) >= np.hypot(*e2) else (e2, e1)
    d = long_d if long else short_d
    return c.mean(axis=0), d / np.linalg.norm(d), float(np.hypot(*d))


def on_hull_boundary(pt, hull, tol=1e-6):
    """点是否落在凸包边界上（顶点或在某条边上）。"""
    n = len(hull)
    for i in range(n):
        p, q = hull[i], hull[(i + 1) % n]
        seg = q - p
        L2 = float(seg @ seg)
        if L2 < 1e-12:
            continue
        t = float(np.clip((pt - p) @ seg / L2, 0.0, 1.0))
        if np.hypot(*(p + t * seg - pt)) <= tol:
            return True
    return False


def test_measurement_line_endpoints_lie_on_the_hull():
    """CWM 线两端都要落在轮廓上；CH 线只有起点在轮廓上，终点落在基准线上。"""
    hull = geometry.convex_hull(two_lobe_points())
    rect = geometry.min_area_rect(hull)

    for pt in rect.cwm_line:
        assert on_hull_boundary(pt, hull), "CWM 端点 %s 不在凸包边界上" % pt

    # CH 的起点（轮廓最高点）在轮廓上
    assert on_hull_boundary(rect.ch_line[0], hull) or \
        on_hull_boundary(rect.ch_line[1], hull)


def test_cwm_line_is_parallel_to_the_long_side():
    """CWM 线必须平行于长边——长边方向就是工具里的基准线方向。

    连两个切点会连出一条斜线，方向已经偏离基准线，不符合标准 2.3 的
    「平行于压接高度基准线」（见 docs/design.md 三、3.5）。
    """
    hull = geometry.convex_hull(two_lobe_points())
    rect = geometry.min_area_rect(hull)
    center, u, _ = axis_of(rect, long=True)
    _, v, _ = axis_of(rect, long=False)

    d = rect.cwm_line[1] - rect.cwm_line[0]
    # 平行于长边 ⇔ 在短边方向上的分量为 0，叉积也为 0
    assert abs(float(d @ v)) < 1e-6
    assert abs(float(d[0] * u[1] - d[1] * u[0])) < 1e-6

    heights = [(p - center) @ v for p in rect.cwm_line]
    assert heights[0] == pytest.approx(heights[1], abs=1e-9)


def densify(poly, step=0.02):
    """把多边形边界按固定弧长加密成密集点，用于和解析解独立对照。"""
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        n = max(2, int(np.hypot(*(q - p)) / step))
        out.append(np.linspace(p, q, n, endpoint=False))
    return np.vstack(out)


def test_cwm_line_sits_at_the_widest_level():
    """线要落在轮廓最宽处，不能固定画在矩形正中。

    这里把边界加密成点再逐高度取样，独立算一遍最宽弦；
    和方法本身（凸包与水平线求交、凹函数在最值处取顶点高度）不是同一套实现。
    """
    hull = geometry.convex_hull(two_lobe_points())
    rect = geometry.min_area_rect(hull)
    center, u, _ = axis_of(rect, long=True)
    _, v, _ = axis_of(rect, long=False)

    dense = densify(hull)
    a, b = (dense - center) @ u, (dense - center) @ v
    best = 0.0
    for level in np.arange(b.min(), b.max(), 0.25):
        pick = np.abs(b - level) <= 0.02
        if pick.sum() >= 2:
            best = max(best, a[pick].max() - a[pick].min())

    width = float(np.hypot(*(rect.cwm_line[1] - rect.cwm_line[0])))
    assert width == pytest.approx(best, rel=1e-3)

    # 而且确实不在正中：矩形正中那一层明显更窄
    mid = np.abs(b) <= 0.02
    assert width > a[mid].max() - a[mid].min() + 1.0


def test_ch_line_is_perpendicular_to_the_long_side():
    """CH 线必须垂直于长边（下基准线）——标准 2.1 量的就是到基准线的垂距。"""
    hull = geometry.convex_hull(two_lobe_points())
    rect = geometry.min_area_rect(hull)
    center, u, _ = axis_of(rect, long=True)
    _, v, H = axis_of(rect, long=False)

    d = rect.ch_line[1] - rect.ch_line[0]
    assert abs(float(d @ u)) < 1e-6, "CH 线和基准线不垂直"

    # 从轮廓最高点一路落到基准线，把短边方向的跨度走满
    proj = [(p - center) @ v for p in rect.ch_line]
    assert min(proj) == pytest.approx(-H / 2, abs=1e-6)
    assert max(proj) == pytest.approx(H / 2, abs=1e-6)


def test_cwm_line_length_never_exceeds_the_reported_value():
    """CWM 线是矩形内部的一条弦，只会比长边短或相等，绝不会超出。

    数值仍取矩形长边（标准要求沿基准线方向量）。实测弦长比长边中位短 0.13%、
    最多短 0.97%——这层微小差异是有意的，见 docs/design.md 三、3.5。
    """
    hull = geometry.convex_hull(two_lobe_points())
    rect = geometry.min_area_rect(hull)
    cwm_len = float(np.hypot(*(rect.cwm_line[1] - rect.cwm_line[0])))
    assert cwm_len <= rect.long_side + 1e-9
    assert cwm_len == pytest.approx(317.9768, rel=1e-4)


def test_ch_line_length_equals_the_reported_value():
    """CH 线长度正好等于短边——起点是轮廓最外点，终点是基准线，中间不打折。

    和 CWM 不同：CWM 是矩形内部的弦，只会比长边短；CH 走满整个跨度，和数值分毫不差。
    """
    hull = geometry.convex_hull(two_lobe_points())
    rect = geometry.min_area_rect(hull)
    ch_len = float(np.hypot(*(rect.ch_line[1] - rect.ch_line[0])))
    assert ch_len == pytest.approx(rect.short_side, rel=1e-12)


def test_rectangle_degrades_to_edge_midpoints():
    """完美矩形上并列点取重心，退化成两条边的中点——和旧画法一致。"""
    rect = geometry.min_area_rect(geometry.convex_hull(rect_points(100, 60)))
    assert rect.cwm_line == pytest.approx(np.array([[0.0, 30.0], [100.0, 30.0]]),
                                          abs=1e-6)
    assert rect.ch_line == pytest.approx(np.array([[50.0, 0.0], [50.0, 60.0]]),
                                         abs=1e-6)


def test_measurement_lines_on_real_label_touch_the_contour():
    import json
    import config

    files = sorted(config.LABELME_DIR.glob("*.json"))
    raw = json.loads(files[0].read_text(encoding="utf-8"))
    shape = [s for s in raw["shapes"] if s["label"] == config.CRIMP_LABEL][0]
    pts = np.asarray(shape["points"], float)
    hull = geometry.convex_hull(pts)
    rect = geometry.min_area_rect(hull)

    for pt in rect.cwm_line:
        assert on_hull_boundary(pt, hull, tol=1e-6), \
            "真实样本上 CWM 端点 %s 悬空了" % pt
    # CH 线的一端落在轮廓上（另一端落在基准线上，不在轮廓上，这是有意的）
    assert any(on_hull_boundary(pt, hull, tol=1e-6) for pt in rect.ch_line), \
        "真实样本上 CH 线没有一端落在轮廓上"


def test_measure_axis_aligned_rectangle():
    r = geometry.measure_ch_cwm(rect_points(100, 60))
    assert r.cwm == pytest.approx(100, rel=1e-6)
    assert r.ch == pytest.approx(60, rel=1e-6)
    assert r.n_points == 4


def test_measure_rotation_invariance():
    # 规格第八节的核心用例：换个角度摆放，测出来必须一样
    base = geometry.measure_ch_cwm(rect_points(100, 60))
    for ang in (30.0, 75.0, -42.0):
        r = geometry.measure_ch_cwm(rect_points(100, 60, ang))
        assert r.cwm == pytest.approx(base.cwm, rel=1e-6)
        assert r.ch == pytest.approx(base.ch, rel=1e-6)


def test_measure_square():
    r = geometry.measure_ch_cwm(rect_points(80, 80))
    assert r.ch == pytest.approx(80, rel=1e-6)
    assert r.cwm == pytest.approx(80, rel=1e-6)


def test_measure_regular_polygon_is_isotropic():
    n = 64
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([60 * np.cos(t), 60 * np.sin(t)])
    r = geometry.measure_ch_cwm(pts)
    assert r.ch == pytest.approx(r.cwm, rel=0.01)
    assert r.ch == pytest.approx(120, rel=0.01)


def test_measure_fill_ratio_is_one_for_rectangle():
    r = geometry.measure_ch_cwm(rect_points(100, 60))
    assert r.fill_ratio == pytest.approx(1.0, rel=1e-6)


def test_measure_fill_ratio_above_one_for_round_shape():
    n = 64
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([60 * np.cos(t), 60 * np.sin(t)])
    r = geometry.measure_ch_cwm(pts)
    assert r.fill_ratio > 1.0


def test_measure_too_few_points():
    with pytest.raises(ValueError) as e:
        geometry.measure_ch_cwm(np.array([[0.0, 0.0], [1.0, 1.0]]))
    assert e.value.status == "too_few_points"


def test_measure_collinear_points():
    pts = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    with pytest.raises(ValueError) as e:
        geometry.measure_ch_cwm(pts)
    assert e.value.status == "degenerate_hull"


def test_measure_real_label_smoke():
    import json
    import config

    files = sorted(config.LABELME_DIR.glob("*.json"))
    assert files, "找不到标注文件，检查 config.LABELME_DIR"
    raw = json.loads(files[0].read_text(encoding="utf-8"))
    shape = [s for s in raw["shapes"] if s["label"] == config.CRIMP_LABEL][0]
    r = geometry.measure_ch_cwm(np.asarray(shape["points"], float))
    assert r.cwm > 0 and r.ch > 0
    assert r.cwm > r.ch              # 压接件是扁的，宽度必然大于高度
    assert r.fill_ratio >= 1.0

# -*- coding: utf-8 -*-
"""压接件轮廓的几何测量：凸包、最小面积外接矩形、CH/CWM。

纯几何计算，不做任何文件读写。所有函数只接受 numpy 数组。
"""
from dataclasses import dataclass

import numpy as np


class GeometryError(ValueError):
    """轮廓几何无法计算。status 说明原因，供调用方写进 CSV。

    继承 ValueError，这样 `pytest.raises(ValueError)` 和
    `except GeometryError` 两种用法都能工作。
    """

    def __init__(self, status):
        super().__init__(status)
        self.status = status


def convex_hull(points):
    """Andrew 单调链求凸包。

    参数：points (N, 2) 像素坐标
    返回：(M, 2) 凸包顶点，逆时针或顺时针顺序，首尾不重复
    抛出：GeometryError("too_few_points") / GeometryError("degenerate_hull")
    """
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise GeometryError("too_few_points")

    uniq = np.unique(pts, axis=0)
    if len(uniq) < 3:
        raise GeometryError("too_few_points")

    order = np.lexsort((uniq[:, 1], uniq[:, 0]))
    p = uniq[order]

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2:
                o, a = h[-2], h[-1]
                cross = (a[0] - o[0]) * (q[1] - o[1]) - (a[1] - o[1]) * (q[0] - o[0])
                if cross <= 0:
                    h.pop()
                else:
                    break
            h.append(q)
        return h

    lower = half(p)
    upper = half(p[::-1])
    hull = np.array(lower[:-1] + upper[:-1], float)

    if len(hull) < 3:
        raise GeometryError("degenerate_hull")
    return hull


@dataclass
class Rect:
    """最小面积外接矩形。"""
    corners: np.ndarray    # (4, 2) 四个角点，逆时针顺序
    long_side: float       # 长边长度
    short_side: float      # 短边长度
    angle_deg: float       # 长边方向相对图像水平轴的夹角，范围 (-90, 90]
    area: float
    # 两条线都和长边（基准线）成固定夹角，画法见 docs/design.md 三、3.5：
    # CWM 线平行于长边，两端都落在轮廓上；CH 线垂直于长边，一端在轮廓上、另一端落在长边上。
    cwm_line: np.ndarray    # (2, 2) CWM 测量线两端点，平行于长边方向
    ch_line: np.ndarray     # (2, 2) CH 测量线两端点，垂直于长边方向


def _tangent_pair(coord, points):
    """在某方向上取到极值的两个点，即轮廓与该方向两条切线的切点。

    矩形的一整条边可能贴住轮廓上的一条边，此时有多个点并列取到极值。
    取这些并列点的重心：结果稳定可复现，而且重心落在那条边上，仍在轮廓上。
    完美矩形上这个重心正好是边的中点。
    """
    lo, hi = float(coord.min()), float(coord.max())
    tol = 1e-9 * max(1.0, abs(lo), abs(hi))
    return (points[coord <= lo + tol].mean(axis=0),
            points[coord >= hi - tol].mean(axis=0))


def _slice(points, a, b, level):
    """凸包与 b = level 这条水平线的交线，返回 (a_min, a_max)。

    没有交点（或只擦到一个点）时返回 None。水平边正好落在该高度时，
    两个端点都是交点，要一起收进来，否则会漏掉整条边。
    """
    xs = []
    n = len(points)
    for i in range(n):
        j = (i + 1) % n
        pb, qb = b[i], b[j]
        if pb == qb:
            if pb == level:
                xs.extend((a[i], a[j]))
            continue
        if min(pb, qb) <= level <= max(pb, qb):
            t = (level - pb) / (qb - pb)
            xs.append(a[i] + t * (a[j] - a[i]))
    if len(xs) < 2:
        return None
    return float(min(xs)), float(max(xs))


def _parallel_chord(points, a, b, origin, u, v):
    """沿 u（矩形长边）方向的最宽弦，两端落在轮廓上。

    这条线才符合标准 2.3「平行于压接高度基准线」的画法：连切点会得到一条斜线，
    方向已经不是基准线方向了。

    凸体被平行线切出的弦长是高度 b 的**凹**函数，分段线性、折点在凸包顶点的高度上，
    所以最大值必在顶点高度取到——逐个顶点高度扫一遍就是精确解，不用搜索。

    并列最大值取这些高度的重心，完美矩形上正好退化成中间那条贯穿线（和
    `_tangent_pair` 的并列处理同一个道理）。
    """
    cuts = []
    for level in np.unique(b):
        seg = _slice(points, a, b, level)
        if seg is not None:
            cuts.append((float(level), seg[0], seg[1]))
    if not cuts:
        return None

    widths = np.array([hi - lo for _, lo, hi in cuts])
    top = float(widths.max())
    tol = 1e-9 * max(1.0, abs(top))
    winners = [c for c, width in zip(cuts, widths) if width >= top - tol]
    level = float(np.mean([w[0] for w in winners]))
    lo = float(np.mean([w[1] for w in winners]))
    hi = float(np.mean([w[2] for w in winners]))

    return np.array([origin + lo * u + level * v,
                     origin + hi * u + level * v])


def _normal_to_baseline(points, across, origin, axis, other):
    """从轮廓在短边方向的最外点，沿垂直方向落到基准线（矩形长边）。

    标准 2.1 把 CH 定义成"压接基部最高点到压接高度基准线的距离"——是到一条**参考线**
    的距离，不是轮廓上两点之间的距离。所以这条线画成垂直投影：起点是轮廓上该方向
    的最外点（落在轮廓上），终点落在矩形长边上。

    这样画出来的线严格垂直于基准线，而且长度正好等于短边，也就是报出的 CH：
    最外点的高度就是短边方向的跨度端点，投影下来自然把整个跨度走满。

    `axis` 是短边方向单位向量（也就是垂线方向），`other` 是长边方向单位向量。
    """
    tip = _tangent_pair(across, points)[1]      # 该方向取到极大那端的切点
    fixed = float((tip - origin) @ other)       # 垂线所在的位置
    return np.array([origin + fixed * other + float(across.min()) * axis,
                     origin + fixed * other + float(across.max()) * axis])


def min_area_rect(hull):
    """旋转卡壳求最小面积外接矩形。

    参数：hull (M, 2) 凸包顶点（必须是凸包，不能是原始轮廓）
    返回：Rect
    """
    hull = np.asarray(hull, float)
    n = len(hull)
    best = None

    for i in range(n):
        edge = hull[(i + 1) % n] - hull[i]
        length = float(np.hypot(edge[0], edge[1]))
        if length < 1e-9:
            continue
        u = edge / length                    # 沿这条边的单位向量
        v = np.array([-u[1], u[0]])          # 垂直方向
        rel = hull - hull[i]
        a = rel @ u
        b = rel @ v
        a0, a1 = float(a.min()), float(a.max())
        b0, b1 = float(b.min()), float(b.max())
        w = a1 - a0
        h = b1 - b0
        # 减去容差是为了让先遇到的等价解胜出，保证结果可复现
        if best is None or w * h < best[0] - 1e-9:
            best = (w * h, u, v, a0, a1, b0, b1, hull[i].copy())

    area, u, v, a0, a1, b0, b1, origin = best
    # 循环里 a/b 只保留了最后一轮的，这里按胜出的 (u, v, origin) 重算
    rel = hull - origin
    a = rel @ u
    b = rel @ v
    a0, a1 = float(a.min()), float(a.max())
    b0, b1 = float(b.min()), float(b.max())

    corners = np.array([
        origin + a0 * u + b0 * v,
        origin + a1 * u + b0 * v,
        origin + a1 * u + b1 * v,
        origin + a0 * u + b1 * v,
    ])

    w = a1 - a0      # u 方向跨度
    h = b1 - b0      # v 方向跨度

    if w >= h:
        # 长边沿 u：CWM 线取 u 方向的最宽弦，CH 线从 b 方向最外点垂直落到长边上
        long_side, short_side = w, h
        cwm_line = _parallel_chord(hull, a, b, origin, u, v)
        ch_line = _normal_to_baseline(hull, b, origin, v, u)
        angle = np.degrees(np.arctan2(u[1], u[0]))
    else:
        # 长边沿 v，两个方向互换
        long_side, short_side = h, w
        cwm_line = _parallel_chord(hull, b, a, origin, v, u)
        ch_line = _normal_to_baseline(hull, a, origin, u, v)
        angle = np.degrees(np.arctan2(v[1], v[0]))

    # 归一化到 (-90, 90]
    while angle > 90:
        angle -= 180
    while angle <= -90:
        angle += 180

    return Rect(corners=corners, long_side=long_side, short_side=short_side,
                angle_deg=float(angle), area=float(area),
                cwm_line=cwm_line, ch_line=ch_line)


@dataclass
class MeasureResult:
    """一个样本的测量结果。ch / cwm 单位为像素。"""
    cwm: float
    ch: float
    angle_deg: float
    fill_ratio: float
    n_points: int
    rect: Rect


def polygon_area(poly):
    """鞋带公式求多边形面积（取绝对值，不依赖顶点方向）。"""
    poly = np.asarray(poly, float)
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def measure_ch_cwm(points):
    """从 crimp border 轮廓顶点算出 CH 和 CWM。

    参数：points (N, 2) 像素坐标，未排序、未去重都可以
    返回：MeasureResult
    抛出：GeometryError
    """
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise GeometryError("too_few_points")

    hull = convex_hull(pts)
    rect = min_area_rect(hull)

    hull_area = polygon_area(hull)
    if hull_area <= 1e-9:
        raise GeometryError("degenerate_hull")

    return MeasureResult(
        cwm=rect.long_side,          # CWM = 长边
        ch=rect.short_side,         # CH = 短边
        angle_deg=rect.angle_deg,
        fill_ratio=rect.area / hull_area,
        n_points=len(pts),
        rect=rect,
    )

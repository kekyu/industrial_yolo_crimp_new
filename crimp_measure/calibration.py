# -*- coding: utf-8 -*-
"""单图像物理尺度标定：Base Thickness（基材厚度，BT）法。

每张显微镜图片独立标定，禁止全批共用一个 mm/px（变倍/裁剪/缩放都会让
像素尺度变化），也禁止按图片分辨率反推。

BT 测量位置（2026-09-30 用户明确定义）：
    BT = inner hit 到 lowest 的距离，标称标准值 0.20 mm。
      - lowest     : 外轮廓 C_outer 沿 CH 测量方向最靠压接基部的点。
                     CH 测量方向严格垂直于 CH 基准线 L_ch_bottom（长轴方向），
                     摆正后即图像竖直向下方向，故 lowest = 摆正后 y 最大的外轮廓点
                     （压接基部外壁，落在 L_ch_bottom 上）。
      - inner hit  : 从 lowest 沿 CH 测量方向向内（摆正后竖直向上）作射线，
                     首次击中内轮廓 C_inner（铜丝区）边界的点。
    BT 线段与 CH 测量方向平行，即严格垂直于 L_ch_bottom（强制方向约束）。

比例尺：
    mm_per_pixel = BASE_THICKNESS_MM / bt_px       # 每张图独立
    Ch_mm = Ch_px × mm_per_pixel （Cw/La 同理；αw 是角度，不换算）

摆正复用 supporting_angle 的倾角算法（cv2.minAreaRect 长轴 → 水平），
与 αw 的计算坐标系完全一致；射线在摆正后的坐标系里求交，再逆旋转回原图
画线（旋转是刚体变换，距离不变，方向严格沿 CH 测量方向）。
"""
from dataclasses import dataclass

import numpy as np

# 端子原材料基材厚度标称值（mm）。BT 标定锚点，不随图变化。
DEFAULT_BASE_THICKNESS_MM = 0.20


class CalibrationError(ValueError):
    """BT 无法可靠计算。status 说明原因，供调用方降级为像素输出。"""

    def __init__(self, status):
        super().__init__(status)
        self.status = status


@dataclass
class BaseThickness:
    """一张图的 BT 标定结果。

    bt_px:   inner hit → lowest 的像素距离（沿 CH 测量方向）
    line:    (2, 2) 原图坐标系测量线 [inner_hit, lowest]，供画图标注
    tilt_deg: 摆正用的倾角（诊断用）
    """
    bt_px: float
    line: np.ndarray
    tilt_deg: float


def _lowest_point(points_aligned):
    """摆正后轮廓的最低点（y 最大者）；底部是一条水平边并列取极值时，
    取并列点重心——落点仍在该边上，且对锯齿抖动稳定。"""
    ys = points_aligned[:, 1]
    y_low = float(ys.max())
    tol = 1e-9 * max(1.0, abs(y_low))
    return points_aligned[ys >= y_low - tol].mean(axis=0), y_low


def _choose_ray_x(outer_aligned, inner_aligned, y_low):
    """选射线的 x 坐标：优先用严格最低点并列组的中心；该位置在内轮廓 x 范围
    之外（旋转往返的亚像素抖动把底边两角拆散、最低点落到轮廓最侧角的情形）
    时，逐级放宽 y 容差重新归组，并在「基部支撑段 ∩ 内轮廓 x 范围」内取最靠近
    原中心的位置。基部是平面，壁厚沿该段一致，这样取不改变 BT 的物理含义。

    返回 None 表示基部支撑段在内轮廓跨度内没有可击中的位置。
    """
    ix0, ix1 = float(inner_aligned[:, 0].min()), float(inner_aligned[:, 0].max())
    inset = 0.02 * (ix1 - ix0)          # 避开内轮廓左右极值点（该处竖弦退化）
    inner_lo, inner_hi = ix0 + inset, ix1 - inset
    for tol_y in (1e-9 * max(1.0, abs(y_low)), 0.5, 2.0):
        group = outer_aligned[outer_aligned[:, 1] >= y_low - tol_y]
        gx0, gx1 = float(group[:, 0].min()), float(group[:, 0].max())
        lo, hi = max(gx0, inner_lo), min(gx1, inner_hi)
        if lo <= hi:
            xc = float(group[:, 0].mean())
            return min(max(xc, lo), hi)
    return None


def _ray_first_hit(poly, x0, y_start):
    """从 (x0, y_start) 沿 y 减小方向（摆正后竖直向上）发射，
    返回首次击中多边形边界的 y 坐标。

    逐条边求与竖线 x=x0 的交点；从下往上走，第一个边界点 = 交点中
    y 最大者（要求严格在起点上方，擦到起点本身的交点不算）。
    凹多边形可能一进一出多次相交，取最靠下的入口交点即内轮廓下包络。
    竖边与射线共线时跳过（近真实数据不出现，且相邻边仍会给出同一交点）。
    """
    hits = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        x1, x2 = float(a[0]), float(b[0])
        if abs(x2 - x1) < 1e-12:
            continue
        if min(x1, x2) - 1e-9 <= x0 <= max(x1, x2) + 1e-9:
            t = (x0 - x1) / (x2 - x1)
            y = float(a[1]) + t * (float(b[1]) - float(a[1]))
            if y < y_start - 1e-6:
                hits.append(y)
    return max(hits) if hits else None


def measure_base_thickness(outer_points, inner_points):
    """计算单张图的 Base Thickness（像素）。

    参数:
        outer_points: 外轮廓 crimp border 点集 (N, 2) 像素坐标
        inner_points: 内轮廓 copper strands 点集 (N, 2) 像素坐标
    返回: BaseThickness(bt_px, line[原图坐标 inner_hit→lowest], tilt_deg)
    抛出: CalibrationError
        - "too_few_points"  : 轮廓点数不足
        - "inner_hit_miss"  : lowest 正上方竖线未击中内轮廓（内轮廓未覆盖基部）
        - "bt_nonpositive"  : 内轮廓最低点在基部外壁之外（轮廓异常/图像颠倒）
    """
    # 延迟导入：geometry_utils 在 supporting_angle/src，调用方（measure_full/
    # engine/measure_run）已把该目录挂进 sys.path。
    from geometry_utils import (ensure_ccw, _tilt_angle_deg, _rotate_about,
                               _points_to_original)

    outer = np.asarray(outer_points, dtype=np.float32)
    inner = np.asarray(inner_points, dtype=np.float32)
    if outer.ndim != 2 or len(outer) < 3 or inner.ndim != 2 or len(inner) < 3:
        raise CalibrationError("too_few_points")

    # 第0步摆正（与 αw 同一套）：长轴水平 → L_ch_bottom 水平、CH 方向为竖直
    outer_ccw = ensure_ccw(outer)
    inner_ccw = ensure_ccw(inner)
    psi, _info = _tilt_angle_deg(outer_ccw)
    center = outer_ccw.mean(axis=0)
    outer_aligned = _rotate_about(outer_ccw, center, psi)
    inner_aligned = _rotate_about(inner_ccw, center, psi)

    # lowest：外轮廓最低点（沿 CH 方向的基部外壁极值）
    _p_lowest_mean, y_low = _lowest_point(outer_aligned)
    x_low = _choose_ray_x(outer_aligned, inner_aligned, y_low)
    if x_low is None:
        raise CalibrationError("inner_hit_miss")

    # inner hit：lowest 沿 CH 方向（竖直向上）首次击中内轮廓边界
    hit_y = _ray_first_hit(inner_aligned, x_low, y_low)
    if hit_y is None:
        raise CalibrationError("inner_hit_miss")
    bt_px = y_low - hit_y
    if bt_px <= 0:
        raise CalibrationError("bt_nonpositive")

    p_hit_aligned = np.array([float(x_low), hit_y], dtype=np.float64)
    p_low_aligned = np.array([float(x_low), y_low], dtype=np.float64)
    # 逆旋转回原图坐标画线（刚体变换，长度不变、仍严格垂直于 L_ch_bottom）
    p_hit = _points_to_original(p_hit_aligned, center, psi)
    p_low = _points_to_original(p_low_aligned, center, psi)

    return BaseThickness(bt_px=round(float(bt_px), 2),
                         line=np.array([p_hit, p_low]),
                         tilt_deg=float(psi))


def mm_per_pixel_for(bt_px, base_thickness_mm=DEFAULT_BASE_THICKNESS_MM):
    """mm/px = 标称基材厚度 / 该图 BT 像素值。bt_px 必须为正。"""
    if bt_px is None or bt_px <= 0:
        raise CalibrationError("bt_nonpositive")
    return base_thickness_mm / float(bt_px)

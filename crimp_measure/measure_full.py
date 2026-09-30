# -*- coding: utf-8 -*-
"""统一测量入口 measure_all()（施工方案 A3 + 2026-09-30 BT 物理标定）

把 Ch/Cw（凸包最小面积外接矩形口径）和 αw/La（P3P4 连线法）合并成
施工方案要求的输出格式：
    measure_all(outer_points, inner_points) -> [
        {"name": "Ch", "value": 0.82, "unit": "mm",
         "line": [[x1, y1], [x2, y2]], "pass": None},
        ...
    ]

- Ch/Cw 失败抛 geometry.GeometryError（外轮廓坏了整体没意义），由批量调用方转 status
- αw/La 无法计算（内轮廓无 V 型槽/外轮廓无凹腔）时降级为 value=None，不抛异常
- 物理尺度（2026-09-30 起默认开启）：每张图独立用 Base Thickness（基材厚度，
  标称 0.20mm）反算 mm_per_pixel，Ch/Cw/La 输出毫米；αw 是角度恒为 deg。
  BT 本身作为第 5 项 "Bt" 输出（自动标定模式下恒为标称值 0.2mm，附 bt_px 与
  mm_per_pixel 供核验）。BT 算不出来（无内轮廓/几何异常）时整组长度项降级为
  像素输出，Bt 为 None，不抛异常。
- 显式传 scale 时跳过自动标定（measure.py --scale 口径），按给定系数换算。
"""
import sys
import warnings
from pathlib import Path

import numpy as np

# supporting_angle 与本包并列，把它的 src 加进搜索路径取 calculate_aw
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "supporting_angle" / "src"))

import geometry
from geometry_utils import calculate_aw, _points_to_original
import calibration as bt_calib


def _px(value):
    """像素值统一取整口径：round(x, 2)，与 measure.py CSV 一致。"""
    return round(float(value), 2)


def _scaled(px_value, scale):
    """mm = round(round(px, 2) * scale, 3)，与 measure.py 换算口径一致。"""
    return round(px_value * scale, 3)


# BT/CH 合理比例带（缩放无关的相对量，只拦截明显几何错误）：
# 真实端子基部壁厚约为压接高度的 0.15~0.35，放宽到 0.08~0.6 只杀异常值
# （射线穿过空腔、轮廓颠倒、内外轮廓错位等），不碰正常数据。
BT_CH_MIN_RATIO = 0.08
BT_CH_MAX_RATIO = 0.6


def _measure_bt(outer_points, inner_points, ch_px):
    """算 BT 并做合理性校验。成功返回 calibration.BaseThickness，
    任何失败（含比例越界）抛 CalibrationError，由调用方降级像素输出。"""
    bt = bt_calib.measure_base_thickness(outer_points, inner_points)
    ratio = bt.bt_px / float(ch_px) if ch_px else 0.0
    if not (BT_CH_MIN_RATIO < ratio < BT_CH_MAX_RATIO):
        raise bt_calib.CalibrationError("bt_out_of_range")
    return bt


def _bt_row(bt, scale_mode, scale, base_thickness_mm):
    """组装第 5 项 Bt。

    scale_mode:
      - "auto":     比例尺由 BT 反算，Bt 数值 = 标称基材厚度（锚点，构造恒等）
      - "explicit": 调用方显式给了 scale，Bt = bt_px × scale（独立测量值）
      - "px":       无比例尺，Bt 输出像素
    """
    if scale_mode == "auto":
        return {"name": "Bt", "value": round(base_thickness_mm, 3),
                "unit": "mm", "line": bt.line, "pass": None,
                "bt_px": bt.bt_px,
                "mm_per_pixel": round(base_thickness_mm / bt.bt_px, 6),
                "base_mm": round(base_thickness_mm, 3)}
    if scale_mode == "explicit":
        return {"name": "Bt", "value": _scaled(bt.bt_px, scale),
                "unit": "mm", "line": bt.line, "pass": None,
                "bt_px": bt.bt_px, "mm_per_pixel": round(float(scale), 6),
                "base_mm": None}
    return {"name": "Bt", "value": bt.bt_px, "unit": "px",
            "line": bt.line, "pass": None,
            "bt_px": bt.bt_px, "mm_per_pixel": None, "base_mm": None}


def _bt_unavailable_row(reason):
    """BT 不可用：长度项保持像素/显式单位，Bt 显示 N/A，原因留给诊断。"""
    return {"name": "Bt", "value": None, "unit": "mm", "line": None,
            "pass": None, "bt_px": None, "mm_per_pixel": None,
            "base_mm": None, "error": reason}


def measure_all(outer_points, inner_points, scale=None, auto_calibrate=True,
                base_thickness_mm=bt_calib.DEFAULT_BASE_THICKNESS_MM):
    """统一测量：Ch / Cw / αw / La / Bt。

    参数:
        outer_points: crimp border 外轮廓点集 (N, 2) 像素坐标
        inner_points: copper strands 内轮廓点集 (N, 2) 像素坐标
        scale: 显式 mm/px 换算系数；给了就用它并跳过 BT 自动标定
        auto_calibrate: True(默认) 时每张图独立按 BT=base_thickness_mm 反算比例尺
        base_thickness_mm: 基材厚度标称值（mm），默认 0.20
    返回: 5 项测量列表，每项 {"name", "value", "unit", "line", "pass"}
        - Ch:  外接矩形短边（mm 或 px）；line 垂直于基准线
        - Cw:  外接矩形长边（mm 或 px）；line 平行于基准线
        - αw:  支撑角（度），line 为 P3P4 线段（原始图像坐标）；
               无法计算时 value/line 为 None
        - La:  |P3P4| 距离（mm 或 px），line 同 αw；无法计算时 value 为 None
        - Bt:  基材厚度（自动标定模式恒为标称 0.2mm），line 为 inner hit→lowest
               （严格沿 CH 测量方向）；附带 bt_px/mm_per_pixel/base_mm 元数据；
               无法标定时 value 为 None
        - pass: 恒为 None，规格判定由上层 limits 完成
    抛出: geometry.GeometryError（外轮廓点数不足/凸包退化时）
    """
    result = geometry.measure_ch_cwm(outer_points)   # Ch/Cw 失败整体抛错

    aw, dbg = calculate_aw(outer_points, inner_points, return_debug=True)
    aw_line = None
    la_px = None
    if aw is not None:
        p3 = _points_to_original(dbg["p3"], dbg["center"], dbg["tilt_deg"])
        p4 = _points_to_original(dbg["p4"], dbg["center"], dbg["tilt_deg"])
        aw_line = np.array([p3, p4])
        # 旋转是刚体变换，摆正坐标系里的 |P3P4| 与原图相等
        la_px = float(np.hypot(*(dbg["p4"] - dbg["p3"])))

    # ---- BT 单图像标定（inner_points 存在才算；失败降级像素，不影响其他项）----
    bt = None
    if inner_points is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bt = _measure_bt(outer_points, inner_points, result.ch)
        except (bt_calib.CalibrationError, ValueError) as exc:
            bt_reason = getattr(exc, "status", None) or type(exc).__name__
            bt = None
    else:
        bt_reason = "no_inner_contour"

    # ---- 决定本图最终比例尺：显式 scale 优先，其次 BT 自动标定，都没有就像素 ----
    if scale is not None:
        eff_scale, scale_mode = float(scale), "explicit"
    elif auto_calibrate and bt is not None:
        eff_scale = base_thickness_mm / bt.bt_px
        scale_mode = "auto"
    else:
        eff_scale, scale_mode = None, "px"

    unit = "mm" if eff_scale else "px"
    ch_px, cw_px = _px(result.ch), _px(result.cwm)
    la_value = None
    if la_px is not None:
        la_px = _px(la_px)
        la_value = _scaled(la_px, eff_scale) if eff_scale else la_px
    rows = [
        {"name": "Ch", "value": _scaled(ch_px, eff_scale) if eff_scale else ch_px,
         "unit": unit, "line": result.rect.ch_line, "pass": None},
        {"name": "Cw", "value": _scaled(cw_px, eff_scale) if eff_scale else cw_px,
         "unit": unit, "line": result.rect.cwm_line, "pass": None},
        {"name": "αw", "value": round(aw, 2) if aw is not None else None,
         "unit": "deg", "line": aw_line, "pass": None},
        {"name": "La", "value": la_value,
         "unit": unit, "line": aw_line, "pass": None},
    ]
    rows.append(_bt_row(bt, scale_mode, eff_scale, base_thickness_mm)
                if bt is not None else _bt_unavailable_row(bt_reason))
    return rows

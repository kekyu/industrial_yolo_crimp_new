# -*- coding: utf-8 -*-
"""统一测量入口 measure_all()（施工方案 A3）

把 Ch/Cw（凸包最小面积外接矩形口径）和 αw/La（P3P4 连线法）合并成
施工方案要求的输出格式：
    measure_all(outer_points, inner_points, scale=None) -> [
        {"name": "Ch", "value": 2.13, "unit": "px",
         "line": [[x1, y1], [x2, y2]], "pass": None},
        ...
    ]

- Ch/Cw 失败抛 geometry.GeometryError（外轮廓坏了整体没意义），由批量调用方转 status
- αw/La 无法计算（内轮廓无 V 型槽/外轮廓无凹腔）时降级为 value=None，不抛异常
- 像素优先阶段：unit=px、pass 恒为 None（规格判定后续接入）；
  scale 给定时 px 项换算成 mm（αw 是角度，恒为 deg）
"""
import sys
from pathlib import Path

import numpy as np

# supporting_angle 与本包并列，把它的 src 加进搜索路径取 calculate_aw
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "supporting_angle" / "src"))

import geometry
from geometry_utils import calculate_aw, _points_to_original


def _px(value):
    """像素值统一取整口径：round(x, 2)，与 measure.py CSV 一致。"""
    return round(float(value), 2)


def _scaled(px_value, scale):
    """mm = round(round(px, 2) * scale, 3)，与 measure.py 换算口径一致。"""
    return round(px_value * scale, 3)


def measure_all(outer_points, inner_points, scale=None):
    """统一测量：Ch / Cw / αw / La。

    参数:
        outer_points: crimp border 外轮廓点集 (N, 2) 像素坐标
        inner_points: copper strands 内轮廓点集 (N, 2) 像素坐标
        scale: mm/px 换算系数；None 时只出像素（像素优先阶段默认）
    返回: 4 项测量列表，每项 {"name", "value", "unit", "line", "pass"}
        - Ch:  外接矩形短边（px 或 mm）；line 垂直于基准线
        - Cw:  外接矩形长边（px 或 mm）；line 平行于基准线
        - αw:  支撑角（度），line 为 P3P4 线段（原始图像坐标）；
               无法计算时 value/line 为 None
        - La:  |P3P4| 距离（px 或 mm），line 同 αw；无法计算时 value 为 None
        - pass: 像素优先阶段恒为 None，规格判定后续接入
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

    unit = "mm" if scale else "px"
    ch_px, cw_px = _px(result.ch), _px(result.cwm)
    la_value = None
    if la_px is not None:
        la_px = _px(la_px)
        la_value = _scaled(la_px, scale) if scale else la_px
    return [
        {"name": "Ch", "value": _scaled(ch_px, scale) if scale else ch_px,
         "unit": unit, "line": result.rect.ch_line, "pass": None},
        {"name": "Cw", "value": _scaled(cw_px, scale) if scale else cw_px,
         "unit": unit, "line": result.rect.cwm_line, "pass": None},
        {"name": "αw", "value": round(aw, 2) if aw is not None else None,
         "unit": "deg", "line": aw_line, "pass": None},
        {"name": "La", "value": la_value,
         "unit": unit, "line": aw_line, "pass": None},
    ]

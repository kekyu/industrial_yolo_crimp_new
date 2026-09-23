# -*- coding: utf-8 -*-
"""measure_full.measure_all 的单元测试（施工方案 A3 统一测量入口）

像素优先阶段：单位 px、pass 恒为 None（规格判定后续接入）。
αw/La 的几何正确性由 supporting_angle 自己的测试覆盖，
这里只测"统一入口"的行为：格式、数值一致性、失败降级、换算。

合成数据构造直接沿用 supporting_angle/tests/test_geometry.py 的
已知答案反推法（OUTER Ω 形凹腔 + make_strands 双 V 槽内轮廓）。
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")  # Windows 控制台 UTF-8，避免中文乱码
# supporting_angle/src 的 geometry_utils（用于计算 αw/La 的期望值）
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "supporting_angle" / "src"))

import geometry
import measure_full
from geometry_utils import calculate_aw, _points_to_original

# ---------------- 模拟数据构造参数（与 supporting_angle 测试同源） ----------------
SHOULDER_Y = 250.0        # 内轮廓两肩 Y（必须为轮廓最高点，保证是凸包顶点）
P3_RIDGE_Y = 270.0        # 凸起峰 P3 的 Y（两 V 槽之间的最高处）
NOTCH_DY = 42.0           # 内轮廓 V 槽深（两肩到槽底的竖直距离）
P3_X = 315.0              # 峰对称轴 X
P4_Y = 238.0              # 外轮廓凹腔底 P4 的 Y（必须在 P3 上方）
DY2 = P3_RIDGE_Y - P4_Y   # P3 → P4 竖直距离 = 32

# 外轮廓：Ω 形开口朝上端子截面（逆时针 12 点），凹腔底 (315, 238) 为 P4
OUTER = np.array([
    [60, 360], [80, 355], [110, 262], [150, 200], [315, 238], [480, 200],
    [500, 256], [560, 290], [570, 330], [520, 355], [380, 360], [200, 358],
], dtype=np.float32)


def make_strands(shift: float) -> np.ndarray:
    """构造顶部"两个 V 槽 + 中间凸起"的内轮廓。shift = 凸起峰横向偏移。"""
    px = P3_X + shift
    ridge = np.array([px, P3_RIDGE_Y])
    left_notch = np.array([px - 30.0, SHOULDER_Y + NOTCH_DY])
    right_notch = np.array([px + 30.0, SHOULDER_Y + NOTCH_DY])
    return np.array([
        [100.0, 262.0], [150.0, 258.0],
        [P3_X - 100.0, SHOULDER_Y],                     # 左肩（凸包顶点）
        left_notch, ridge, right_notch,
        [P3_X + 100.0, SHOULDER_Y],                     # 右肩（凸包顶点）
        [480.0, 258.0], [480.0, 380.0], [350.0, 380.0], [200.0, 380.0], [100.0, 380.0],
    ], dtype=np.float32)


def expected_angle(shift: float) -> float:
    """P3P4 连线与垂直方向的期望锐夹角：atan2(|shift|, DY2)。"""
    return float(np.rad2deg(np.arctan2(abs(shift), DY2)))


def get(rows, name):
    return next(r for r in rows if r["name"] == name)


# ---------------------------------------------------------------- 格式与像素单位
def test_format_and_pixel_units():
    """4 项测量，顺序 Ch/Cw/αw/La，键集为方案格式，像素阶段 unit=px、pass=None"""
    rows = measure_full.measure_all(OUTER, make_strands(9.0))
    assert [r["name"] for r in rows] == ["Ch", "Cw", "αw", "La"]
    for r in rows:
        assert set(r) == {"name", "value", "unit", "line", "pass"}
        assert r["pass"] is None
    assert [get(rows, n)["unit"] for n in ("Ch", "Cw", "La")] == ["px"] * 3
    assert get(rows, "αw")["unit"] == "deg"


# ---------------------------------------------------------------- Ch/Cw 与现有实现一致
def test_ch_cw_match_existing_geometry():
    """Ch/Cw 的数值和画线坐标必须与 geometry.measure_ch_cwm 完全一致"""
    rows = measure_full.measure_all(OUTER, make_strands(9.0))
    exp = geometry.measure_ch_cwm(OUTER)
    assert get(rows, "Ch")["value"] == round(exp.ch, 2)
    assert get(rows, "Cw")["value"] == round(exp.cwm, 2)
    np.testing.assert_allclose(get(rows, "Ch")["line"], exp.rect.ch_line)
    np.testing.assert_allclose(get(rows, "Cw")["line"], exp.rect.cwm_line)


# ---------------------------------------------------------------- αw/La 已知答案
def test_alpha_la_known_shift():
    """shift=9px：αw ≈ atan2(9,32)=15.70°，La = √(9²+32²)≈33.24px，
    line 为 P3P4 线段（原始图像坐标），两端距离 = La"""
    shift = 9.0
    rows = measure_full.measure_all(OUTER, make_strands(shift))
    aw_exp = expected_angle(shift)
    la_exp = float(np.hypot(shift, DY2))

    a, la = get(rows, "αw"), get(rows, "La")
    assert abs(a["value"] - aw_exp) < 1.0
    assert abs(la["value"] - la_exp) < 0.05
    # αw 与 La 共用 P3P4 线，且两端点间距等于 La（像素）
    np.testing.assert_allclose(la["line"], a["line"])
    line_len = float(np.hypot(*(la["line"][1] - la["line"][0])))
    assert abs(line_len - la_exp) < 0.05


# ---------------------------------------------------------------- αw 失败降级
def test_convex_inner_alpha_la_none():
    """内轮廓无 V 型槽 → αw/La 降级为 None，Ch/Cw 不受影响"""
    convex_inner = np.array([
        [100, 350], [100, 245], [300, 235], [400, 245], [400, 350], [200, 355],
    ], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = measure_full.measure_all(OUTER, convex_inner)
    assert get(rows, "αw")["value"] is None
    assert get(rows, "αw")["line"] is None
    assert get(rows, "La")["value"] is None
    assert get(rows, "Ch")["value"] is not None
    assert get(rows, "Cw")["value"] is not None


# ---------------------------------------------------------------- mm 换算
def test_scale_converts_to_mm():
    """scale 给定时 px 项换算成 mm（αw 角度恒为 deg）；换算口径与 measure.py 一致：
    mm = round(round(px, 2) * scale, 3)"""
    rect = np.array([[0, 0], [100, 0], [100, 20], [0, 20]], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # 外轮廓无凹腔，αw 报警可忽略
        rows = measure_full.measure_all(rect, make_strands(9.0), scale=0.0042)
    assert get(rows, "Ch")["unit"] == "mm"
    assert get(rows, "Ch")["value"] == round(round(20.0, 2) * 0.0042, 3)
    assert get(rows, "Cw")["value"] == round(round(100.0, 2) * 0.0042, 3)
    assert get(rows, "La")["unit"] == "mm"
    assert get(rows, "αw")["unit"] == "deg"

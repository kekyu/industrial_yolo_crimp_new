# -*- coding: utf-8 -*-
"""measure_full.measure_all 的单元测试（施工方案 A3 + 2026-09-30 BT 物理标定）

合成 OUTER 夹具的内轮廓底部(y=380)在外部轮廓底部(y=360)之下，BT 无法标定，
故该夹具上长度项保持像素输出、Bt 为 None（用于覆盖像素/降级路径）；
BT 毫米标定的正确性由本文件后半的专用矩形夹具（已知 50px 底厚）覆盖。
αw/La 的几何正确性由 supporting_angle 自己的测试覆盖。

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
    """5 项测量，顺序 Ch/Cw/αw/La/Bt；该夹具 BT 不可标定(内轮廓底在外部轮廓底
    之下)→ 长度项保持 px、Bt 为 None，pass 恒为 None。"""
    rows = measure_full.measure_all(OUTER, make_strands(9.0))
    assert [r["name"] for r in rows] == ["Ch", "Cw", "αw", "La", "Bt"]
    base_keys = {"name", "value", "unit", "line", "pass"}
    for r in rows:
        assert base_keys <= set(r)
        assert r["pass"] is None
    assert [get(rows, n)["unit"] for n in ("Ch", "Cw", "La")] == ["px"] * 3
    assert get(rows, "αw")["unit"] == "deg"
    assert get(rows, "Bt")["value"] is None
    assert get(rows, "Bt")["mm_per_pixel"] is None
    assert get(rows, "Bt")["error"] == "bt_out_of_range"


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


# ---------------------------------------------------------------- BT 自动物理标定
# 物理一致的矩形端子夹具: 外轮廓 480×300, 内轮廓底部壁厚 50px(其余间隙 40)。
CAL_OUTER = np.array([[60, 100], [540, 100], [540, 400], [60, 400]],
                     dtype=np.float32)
CAL_INNER = np.array([[100, 140], [500, 140], [500, 350], [100, 350]],
                     dtype=np.float32)
BT_GAP_PX = 50.0


def _cal_rows(outer=CAL_OUTER, inner=CAL_INNER):
    """矩形无 V 槽/凹腔, αw 必报警, 测试统一静音。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return measure_full.measure_all(outer, inner)


def test_bt_anchor_and_mm_per_pixel():
    """BT=inner hit(350)→lowest(400) 竖直距离 50px; 比例尺 0.2/50=0.004 mm/px;
    Bt 数值恒为标称 0.2mm。"""
    rows = _cal_rows()
    bt = get(rows, "Bt")
    assert bt["unit"] == "mm" and bt["value"] == 0.2
    assert bt["bt_px"] == BT_GAP_PX
    assert bt["mm_per_pixel"] == 0.004
    # 测量线 inner hit→lowest, 长度即 BT, 方向竖直
    line = bt["line"]
    np.testing.assert_allclose(line, [[300, 350], [300, 400]], atol=1e-6)
    line_len = float(np.hypot(*(line[1] - line[0])))
    assert abs(line_len - BT_GAP_PX) < 1e-6


def test_lengths_converted_per_image():
    """Ch=300px→1.2mm, Cw=480px→1.92mm；长度项单位 mm, αw 恒 deg。"""
    rows = _cal_rows()
    assert get(rows, "Ch")["value"] == 1.2
    assert get(rows, "Cw")["value"] == 1.92
    assert get(rows, "Ch")["unit"] == get(rows, "Cw")["unit"] == "mm"
    assert get(rows, "αw")["unit"] == "deg"


def test_bt_line_perpendicular_to_baseline():
    """强制方向约束: BT 线必须平行于 CH 测量方向(垂直于 Cw 基准线)。
    把夹具整体倾斜 15° 后, 物理尺寸不变, 垂直约束仍成立。"""
    from geometry_utils import _rotate_about
    center = CAL_OUTER.mean(axis=0)
    tilted_o = _rotate_about(CAL_OUTER.astype(np.float64), center, -15.0)
    tilted_i = _rotate_about(CAL_INNER.astype(np.float64), center, -15.0)
    rows = _cal_rows(tilted_o, tilted_i)
    bt = get(rows, "Bt")
    assert abs(bt["bt_px"] - BT_GAP_PX) < 0.05          # 刚体旋转距离不变
    bt_v = bt["line"][1] - bt["line"][0]
    cw_v = get(rows, "Cw")["line"][1] - get(rows, "Cw")["line"][0]
    ch_v = get(rows, "Ch")["line"][1] - get(rows, "Ch")["line"][0]
    assert abs(float(np.dot(bt_v, cw_v) /
                     (np.linalg.norm(bt_v) * np.linalg.norm(cw_v)))) < 1e-6
    # BT 与 Ch 测量方向平行（同向/反向都算平行）
    assert abs(abs(float(np.dot(bt_v, ch_v) /
                        (np.linalg.norm(bt_v) * np.linalg.norm(ch_v)))) - 1) < 1e-6


def test_scale_is_per_image():
    """同一张端子放大 2 倍重拍: bt_px 翻倍、mm_per_pixel 减半,
    但 Ch/Cw/Bt 的毫米结果必须逐位一致 —— 证明比例尺逐图独立且不依赖分辨率。"""
    rows1 = _cal_rows()
    rows2 = _cal_rows(CAL_OUTER * 2.0, CAL_INNER * 2.0)
    assert get(rows2, "Bt")["bt_px"] == BT_GAP_PX * 2
    assert get(rows2, "Bt")["mm_per_pixel"] == 0.002
    for name in ("Ch", "Cw", "Bt"):
        assert get(rows1, name)["value"] == get(rows2, name)["value"]


def test_bt_failure_keeps_pixel():
    """BT 比例越界(内轮廓贴底 2px, bt/Ch≈0.007<0.08)→ 不标定, 长度项回退像素,
    Bt=None, 但 Ch/Cw 照常输出不报错。"""
    outer = np.array([[0, 0], [400, 0], [400, 300], [0, 300]], dtype=np.float32)
    inner = np.array([[40, 20], [360, 20], [360, 298], [40, 298]], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = measure_full.measure_all(outer, inner)
    assert get(rows, "Ch")["unit"] == "px"
    assert get(rows, "Bt")["value"] is None
    assert get(rows, "Bt")["error"] == "bt_out_of_range"

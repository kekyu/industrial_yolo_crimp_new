# -*- coding: utf-8 -*-
"""
geometry_utils.calculate_aw 的单元测试（CLAUDE.md §5 测试要求）

用法：
    python -m pytest tests/test_geometry.py -v
    python tests/test_geometry.py        # 无 pytest 环境时直接运行

模拟数据构造原理（P3P4 连线法，已知答案反推输入）：
    外轮廓 = Ω 形凹腔（开口朝上）：
        左/右肩位于轮廓最高点（y = 200，必须为全局最小 y，保证是凸包顶点），
        凹腔底 P4 = (315, 238) 深 38px，位于 P3 上方（第三版 P4 定义：
        "P3 上方的外轮廓最凹陷处" = 缺陷段内 y < P3.y 的点中距弦最深的局部谷底）
    内轮廓 = 矩形主体 + 顶部"两个 V 槽 + 中间凸起"结构：
        左肩 (215, 250) / 右肩 (415, 250) 为全局最高点（凸包顶点），
        左槽底 (P3x-30, 292) / 右槽底 (P3x+30, 292) 深 42px，
        凸起峰 P3 = (315 + shift, 270) 深 20px（明显浅于槽底，显著峰判据通过），
        shift 模拟"铜芯相对外壳凹腔的横向偏移"，P3P4 连线随 shift 倾斜。
    期望支撑角 = atan2(|shift|, P3y - P4y) = atan2(|shift|, 32)。
    凸包顶点约束（构造的关键，旧版经验沿用）：
        - 两肩必须是轮廓的最高点，否则凸包顶部边会从两端角点水平跨过，
          两肩被跳过，缺陷 start/end 变成两端角点
        - far 点深度需超过 max(2px, 短轴 × 2%) 阈值
        - "开口朝上"判据：两肩 y < far y（far 低于质心也不误杀，见深槽用例）
        - 峰深度必须 < 0.8 × 槽底深度，否则被判为毛刺（单 V 槽 → None）
    整体旋转 rotate_deg 后再输入，可同时验证"摆正是否恢复倾斜"。

注意：shift = 0 时 P3P4 完全竖直（0°），凸包缺陷依然成立，故 0° 用例可用
shift = 1（1.79°）近似，单独构造。
"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")  # Windows 控制台 UTF-8，避免中文乱码
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.geometry_utils import calculate_aw

# ---------------- 模拟数据构造参数 ----------------
SHOULDER_Y = 250.0        # 内轮廓两肩 Y（必须为轮廓最高点，保证是凸包顶点）
P3_RIDGE_Y = 270.0        # 凸起峰 P3 的 Y（两 V 槽之间的最高处）
NOTCH_DY = 42.0           # 内轮廓 V 槽深（两肩到槽底的竖直距离）
P3_X = 315.0              # 峰对称轴 X（P4 也在该轴上，shift=0 时 P3P4 完全竖直）
P4_Y = 238.0              # 外轮廓凹腔底 P4 的 Y（必须在 P3 上方：238 < 270）
DY2 = P3_RIDGE_Y - P4_Y   # P3 → P4 竖直距离 = 32
ANGLE_TOL_DEG = 1.0       # 角度断言容差（±1°，含 int32 化整误差）

# 外轮廓：Ω 形开口朝上端子截面（逆时针 12 点）。
# 两肩 (150,200)/(480,200) 为全局最高点，凹腔底 (315,238) 是 P3 上方唯一的凹痕谷底；
# 底部左右对称（y=360/360）避免触发摆正验证警告。
OUTER = np.array([
    [60, 360], [80, 355], [110, 262], [150, 200], [315, 238], [480, 200],
    [500, 256], [560, 290], [570, 330], [520, 355], [380, 360], [200, 358],
], dtype=np.float32)

# 凹腔在 P3 下方（第三版定义退化场景）：
# 凹腔底 (315, 352) 深 112px 位于 P3(270) 下方，P3 上方段内只有两肩、无任何凹痕
# → P4 定位失败 → 整体无法计算（用例 11）
OUTER_DEEP_BELOW = np.array([
    [60, 360], [80, 355], [110, 262], [150, 240], [315, 352], [480, 240],
    [500, 256], [560, 290], [570, 330], [520, 355], [380, 360], [200, 358],
], dtype=np.float32)

# 凹腔在 P3 下方 + P3 上方有浅凹痕（第三版定义的差异场景，用例 10）：
# 凹腔底 (315, 352) 在 P3 下方被排除；顶边浅凹痕 (315, 246) 深 6px 在 P3 上方
# 且是范围内最深的局部谷 → P4 应取浅凹痕而非深凹腔底
OUTER_SHALLOW_ABOVE = np.array([
    [60, 360], [80, 355], [110, 262], [150, 240], [280, 244], [315, 246], [350, 244],
    [315, 352], [480, 240], [500, 256], [560, 290], [570, 330], [520, 355], [380, 360], [200, 358],
], dtype=np.float32)

# 凸外轮廓（旧版横条）：无开口朝上凹腔，用于"外轮廓无凹陷 → None"用例
CONVEX_OUTER = np.array([
    [60, 360], [80, 355], [110, 262], [180, 240], [300, 236], [420, 240],
    [500, 256], [560, 290], [570, 330], [520, 355], [380, 360], [200, 358],
], dtype=np.float32)


def make_strands(shift: float, ridge_y: float = P3_RIDGE_Y,
                 notch_dy: float = NOTCH_DY, span: float = 100.0,
                 half_w: float = 30.0) -> np.ndarray:
    """
    构造顶部"两个 V 槽 + 中间凸起"的内轮廓（逆时针 12 点）。
    shift = 铜芯凸起峰相对外壳凹腔的横向偏移（像素），P3P4 连线随 shift 倾斜。
    ridge_y / notch_dy / span / half_w 供深槽用例等变体复用。
    """
    px = P3_X + shift
    ridge = np.array([px, ridge_y])                    # 凸起峰 = 铜芯尖端 P3
    left_notch = np.array([px - half_w, SHOULDER_Y + notch_dy])    # 左 V 槽底
    right_notch = np.array([px + half_w, SHOULDER_Y + notch_dy])   # 右 V 槽底
    return np.array([
        [100.0, 262.0], [150.0, 258.0],
        [P3_X - span, SHOULDER_Y],                     # 左肩（凸包顶点）
        left_notch, ridge, right_notch,
        [P3_X + span, SHOULDER_Y],                     # 右肩（凸包顶点）
        [480.0, 258.0], [480.0, 380.0], [350.0, 380.0], [200.0, 380.0], [100.0, 380.0],
    ], dtype=np.float32)


def expected_angle(shift: float, dy2: float = DY2) -> float:
    """与 make_strands 对应的期望支撑角：atan2(|shift|, dy2)（P3P4 与垂直方向锐夹角）。"""
    return float(np.rad2deg(np.arctan2(abs(shift), dy2)))


def rotate_all(outer: np.ndarray, inner: np.ndarray, deg: float):
    """
    将内外轮廓整体绕外轮廓质心视觉旋转 deg 度（模拟拍摄倾斜）。
    视觉旋转矩阵 R_vis(δ) = [[cosδ, sinδ], [-sinδ, cosδ]]。
    """
    center = outer.mean(axis=0)
    rad = np.deg2rad(deg)
    M = np.array([[np.cos(rad), np.sin(rad)], [-np.sin(rad), np.cos(rad)]])
    return (outer - center) @ M.T + center, (inner - center) @ M.T + center


# ---------------------------------------------------------------- 用例 1~3：已知角度
def test_support_angle_15deg():
    """P3P4 偏移 9px（≈15°）→ 输出 ≈ atan2(9, 32) = 15.70°"""
    shift = round(DY2 * np.tan(np.deg2rad(15.0)))
    aw = calculate_aw(OUTER, make_strands(shift))
    exp = expected_angle(shift)
    print(f"\n[15°用例] shift={shift}px, 期望 {exp:.2f}°, 实测 {aw:.2f}°")
    assert aw is not None and abs(aw - exp) < ANGLE_TOL_DEG


def test_support_angle_0deg():
    """P3P4 近垂直（shift=1px → 1.79°）→ 输出 < 2.5°（CLAUDE.md §5：垂直 → 0°）"""
    aw = calculate_aw(OUTER, make_strands(1.0))
    print(f"[0°用例]  shift=1px, 期望 1.79°, 实测 {aw:.2f}°")
    assert aw is not None and aw < 2.5


def test_support_angle_30deg():
    """P3P4 偏移 18px（≈30°）→ 输出 ≈ atan2(18, 32) = 29.36°（CLAUDE.md §5：30° → 30°）"""
    shift = round(DY2 * np.tan(np.deg2rad(30.0)))
    aw = calculate_aw(OUTER, make_strands(shift))
    exp = expected_angle(shift)
    print(f"[30°用例] shift={shift}px, 期望 {exp:.2f}°, 实测 {aw:.2f}°")
    assert aw is not None and abs(aw - exp) < ANGLE_TOL_DEG


# ---------------------------------------------------------------- 用例 4：深 V 槽（真实数据回归）
def test_deep_notch_below_centroid():
    """深 V 槽槽底低于质心（真实数据实测）→ 仍应正确计算，不得误判 N/A"""
    deep_dy = 80.0        # 深槽：槽深 80px，槽底 y = 330
    ridge_y = SHOULDER_Y + 30.0   # 峰 y = 280（峰深 30 < 0.8×80=64 显著）
    dy2 = ridge_y - P4_Y          # P3 → P4 竖直距离 = 42
    shift = round(dy2 * np.tan(np.deg2rad(15.0)))
    deep_inner = make_strands(shift, ridge_y=ridge_y, notch_dy=deep_dy)
    aw = calculate_aw(OUTER, deep_inner)
    exp = expected_angle(shift, dy2)
    centroid_y = deep_inner[:, 1].mean()
    print(f"\n[深槽用例] 槽底 y={SHOULDER_Y + deep_dy:.0f} vs 质心 y={centroid_y:.1f}"
          f"（槽底更低，旧'质心之上'判据会误杀）; 期望 {exp:.2f}°, 实测 {aw:.2f}°")
    assert aw is not None and abs(aw - exp) < ANGLE_TOL_DEG


# ---------------------------------------------------------------- 用例 5：摆正验证
def test_straightening_tilted_input():
    """内外轮廓整体倾斜 -8°（右端下垂）输入 → 第0步摆正后角度仍 ≈ 15°"""
    shift = round(DY2 * np.tan(np.deg2rad(15.0)))
    outer_tilt, inner_tilt = rotate_all(OUTER, make_strands(shift), -8.0)
    aw = calculate_aw(outer_tilt, inner_tilt)
    exp = expected_angle(shift)
    print(f"[摆正用例] 整体倾斜 -8° 输入，期望 {exp:.2f}°, 实测 {aw:.2f}°")
    assert aw is not None and abs(aw - exp) < ANGLE_TOL_DEG


# ---------------------------------------------------------------- 用例 6：内轮廓无 V 型槽
def test_convex_inner_returns_none():
    """内轮廓完全凸（无 V 型槽）→ 返回 None 并抛出警告（CLAUDE.md §4）"""
    convex_inner = np.array([
        [100, 350], [100, 245], [300, 235], [400, 245], [400, 350], [200, 355],
    ], dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        aw = calculate_aw(OUTER, convex_inner)
    assert aw is None
    assert any("无 V 型槽" in str(w.message) for w in caught), "应抛出无 V 型槽警告"
    print("[无槽用例] 返回 None 并警告：", str(caught[-1].message))


# ---------------------------------------------------------------- 用例 7：单 V 槽（无中间凸起）
def test_single_notch_returns_none():
    """内轮廓只有单个 V 槽（无两槽之间的凸起）→ 无法定位 P3，返回 None 并警告（CLAUDE.md §4）"""
    px = P3_X + 10.0
    single = np.array([
        [100.0, 262.0], [150.0, 258.0],
        [P3_X - 100.0, SHOULDER_Y], [px, SHOULDER_Y + NOTCH_DY], [P3_X + 100.0, SHOULDER_Y],
        [480.0, 258.0], [480.0, 380.0], [350.0, 380.0], [200.0, 380.0], [100.0, 380.0],
    ], dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        aw = calculate_aw(OUTER, single)
    assert aw is None
    assert any("两个 V 槽" in str(w.message) for w in caught), "应抛出无法定位 P3 警告"
    print("[单槽用例] 返回 None 并警告：", str(caught[-1].message))


# ---------------------------------------------------------------- 用例 8：外轮廓无凹腔
def test_outer_without_notch_returns_none():
    """外轮廓无开口朝上凹腔（纯凸横条）→ 无法定位 P4，返回 None 并警告（CLAUDE.md §4）"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        aw = calculate_aw(CONVEX_OUTER, make_strands(9.0))
    assert aw is None
    assert any("P3 上方" in str(w.message) for w in caught), "应抛出外轮廓无凹陷警告"
    print("[外轮廓无凹腔用例] 返回 None 并警告：", str(caught[-1].message))


# ---------------------------------------------------------------- 用例 9：点序无关性
def test_cw_input_same_result():
    """顺时针点序输入与逆时针输入结果一致（ensure_ccw 方向统一）"""
    aw_cw = calculate_aw(OUTER[::-1], make_strands(9.0)[::-1])
    aw_ccw = calculate_aw(OUTER, make_strands(9.0))
    assert aw_cw is not None and aw_ccw is not None
    assert abs(aw_cw - aw_ccw) < 1e-6
    print(f"[点序用例] CW {aw_cw:.2f}° vs CCW {aw_ccw:.2f}° 一致")


# ---------------------------------------------------------------- 用例 10：P4 取 P3 上方浅凹痕
def test_p4_prefers_shallow_notch_above_p3():
    """凹腔在 P3 下方 + P3 上方有浅凹痕 → P4 取浅凹痕（第三版定义核心用例）"""
    dy2 = P3_RIDGE_Y - 246.0   # 浅凹痕 P4 = (315, 246)，P3 → P4 竖直距离 = 24
    shift = round(dy2 * np.tan(np.deg2rad(15.0)))
    aw = calculate_aw(OUTER_SHALLOW_ABOVE, make_strands(shift))
    exp = expected_angle(shift, dy2)
    print(f"\n[浅凹痕用例] 深凹腔底(315,352)在 P3 下方应被排除，"
          f"P4 取顶边浅凹痕(315,246); 期望 {exp:.2f}°, 实测 {aw:.2f}°")
    assert aw is not None and abs(aw - exp) < ANGLE_TOL_DEG


# ---------------------------------------------------------------- 用例 11：P3 上方无凹痕
def test_cavity_only_below_p3_returns_none():
    """凹腔在 P3 下方且 P3 上方无任何凹痕 → P4 定位失败，返回 None 并警告（CLAUDE.md §4）"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        aw = calculate_aw(OUTER_DEEP_BELOW, make_strands(9.0))
    assert aw is None
    assert any("P3 上方" in str(w.message) for w in caught), "应抛出无法定位 P4 警告"
    print("[凹腔在P3下方用例] 返回 None 并警告：", str(caught[-1].message))


# ---------------------------------------------------------------- 直接运行入口
if __name__ == "__main__":
    cases = [
        test_support_angle_15deg,
        test_support_angle_0deg,
        test_support_angle_30deg,
        test_deep_notch_below_centroid,
        test_straightening_tilted_input,
        test_convex_inner_returns_none,
        test_single_notch_returns_none,
        test_outer_without_notch_returns_none,
        test_cw_input_same_result,
        test_p4_prefers_shallow_notch_above_p3,
        test_cavity_only_below_p3_returns_none,
    ]
    passed = 0
    for case in cases:
        try:
            case()
            print(f"PASS  {case.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {case.__name__}: {e}")
    print(f"\n{passed}/{len(cases)} 个用例通过")
    sys.exit(0 if passed == len(cases) else 1)

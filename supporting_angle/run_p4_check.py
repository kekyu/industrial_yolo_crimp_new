# -*- coding: utf-8 -*-
"""
run_p4_check.py — 一次性核验脚本：按新定义定位 P4 并在已标 P3 的图上加标

P4 新定义（用户 2026-09-22 口述）：
    P4 = P3 上方的外轮廓的最凹陷处
    即在摆正坐标系中，外轮廓顶边缺陷段内、y < P3.y 的点中，
    距凸包弦最深的局部谷底（凹痕）。无显著凹痕（<2px）时退化为该段最深处并警告。

只处理一张：1.27.902144.公2 7#，输出带 _p4 后缀的新文件，不动已确认的 P3 图。
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")  # Windows 控制台 UTF-8，避免中文乱码
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data_loader import load_contours
from geometry_utils import (
    _find_ridge_between_notches,
    _find_top_notch,
    _rotate_about,
    _tilt_angle_deg,
    ensure_ccw,
)

NAME = "1.27.902144.公2 7#"
JSON_DIR = Path("D:/AI coding/new/labelme")
PHOTO_DIR = Path("D:/AI coding/new/pred_vis")
P3_PNG = Path("D:/AI coding/Suppoting angel/old") / f"{NAME}.png"   # 已标 P3 的图
OUT_PNG = Path("D:/AI coding/Suppoting angel/old") / f"{NAME}_p4.png"

COLOR_P4 = (0, 0, 255)      # P4 红色（BGR）
FONT = cv2.FONT_HERSHEY_SIMPLEX


def locate_p4_above_p3(outer_a: np.ndarray, p3: np.ndarray):
    """
    摆正坐标系中定位 P4：P3 上方（y < P3.y）外轮廓顶边段内距凸包弦最深的局部谷底。
    返回 (p4_float64_xy, 凹深px)；找不到 P3 上方段内点时返回 (None, 0.0)。
    """
    co = np.rint(outer_a).astype(np.int32)
    hull = cv2.convexHull(co, returnPoints=False)
    defects = cv2.convexityDefects(co, hull)
    best = None
    for row in defects.reshape(-1, 4):
        s, e, f, fx = row
        if fx / 256.0 < 2:
            continue
        if co[s][1] < co[f][1] and co[e][1] < co[f][1]:  # 开口朝上
            if best is None or fx > best[0]:
                best = (fx, s, e, f)
    if best is None:
        return None, 0.0
    _, s, e, _ = best
    n = len(co)
    seg = (list(range(s, n)) + list(range(0, e + 1))) if s > e else list(range(s, e + 1))
    above = co[seg][co[seg][:, 1] < p3[1]]
    if len(above) == 0:
        return None, 0.0
    ys = above[:, 1].astype(np.float64)
    chord_y = float(co[s][1])
    # 局部谷 = y 局部最大；相邻索引同属一个凹痕平台，合并为一组
    valleys = [i for i in range(1, len(ys) - 1) if ys[i] >= ys[i - 1] and ys[i] >= ys[i + 1]]
    groups = []
    for i in valleys:
        if groups and i - groups[-1][-1] <= 1:
            groups[-1].append(i)
        else:
            groups.append([i])
    depths = sorted(((float(ys[g].max()) - chord_y), g) for g in groups if g)
    if not depths:
        return None, 0.0
    best_d, best_g = depths[-1]
    if best_d < 2.0:
        # 无显著凹痕：退化为 P3 上方段内最深处，提示人工核对
        print(f"  [警告] P3 上方外轮廓无显著凹痕（最深深 {best_d:.1f}px < 2px），"
              f"退化为该段最深处，请人工核对")
        i = int(np.argmax(ys))
        return above[i].astype(np.float64), best_d
    return above[best_g].mean(axis=0).astype(np.float64), best_d


def main() -> None:
    outer, inner = load_contours(JSON_DIR / f"{NAME}.json")
    outer = ensure_ccw(outer)
    inner = ensure_ccw(inner)
    psi, _ = _tilt_angle_deg(outer)
    center = outer.mean(axis=0)
    outer_a = _rotate_about(outer, center, psi)
    inner_a = _rotate_about(inner, center, psi)

    si, ei, _, _ = _find_top_notch(inner_a)
    p3 = _find_ridge_between_notches(inner_a, si, ei)
    if p3 is None:
        print("P3 定位失败，中止")
        return
    p4_a, depth = locate_p4_above_p3(outer_a, p3)
    if p4_a is None:
        print("P4 定位失败（P3 上方无外轮廓段内点），中止")
        return

    # 坐标回原图
    def to_original(p: np.ndarray) -> np.ndarray:
        return _rotate_about(np.asarray(p, dtype=np.float64), center, -psi)

    p3o, p4o = to_original(p3), to_original(p4_a)
    print(f"P3 摆正 ({p3[0]:.1f}, {p3[1]:.1f}) -> 原图 ({p3o[0]:.1f}, {p3o[1]:.1f})")
    print(f"P4 摆正 ({p4_a[0]:.1f}, {p4_a[1]:.1f}) -> 原图 ({p4o[0]:.1f}, {p4o[1]:.1f})，"
          f"凹深 {depth:.1f}px")
    dx, dy = abs(p4o[0] - p3o[0]), abs(p4o[1] - p3o[1])
    print(f"P3P4 竖直距离 {dy:.1f}px，横向偏移 {dx:.1f}px")

    # 在已标 P3 的 PNG 上加画 P4
    buf = np.fromfile(str(P3_PNG), dtype=np.uint8)
    canvas = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if canvas is None:
        print(f"读取已标图失败: {P3_PNG}")
        return
    p4c = tuple(np.round(p4o).astype(int))
    cv2.circle(canvas, p4c, 8, COLOR_P4, -1)
    cv2.putText(canvas, "P4", (p4c[0] + 12, p4c[1] - 8), FONT, 0.7, COLOR_P4, 2)
    ok, out_buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    OUT_PNG.write_bytes(out_buf.tobytes())
    print(f"已输出: {OUT_PNG}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
visualize.py — 支撑角测量结果批量可视化脚本

用法:
    python visualize.py                          # 默认读 data/，输出到 output/
    python visualize.py --input DIR --output DIR
    python visualize.py --background output/real --files "1.json,2.json"

流程:
    1. 遍历 input 目录下所有 Labelme JSON（--files 可只处理指定文件）
    2. src/data_loader 读取 crimp_border / copper_strands 轮廓
    3. src/geometry_utils.calculate_aw 计算支撑角（含第0步摆正、第2步 P3/P4 定位）
    4. 可视化输出（背景优先级：--background 目录下同名照片 > JSON 内嵌图 > 空白画布）:
        - 照片/内嵌图背景：直接在原图上叠加绘制（坐标逆向旋转回原图，
          便于与标注照片肉眼比对）
        - 空白画布：绘制摆正后的轮廓
        叠加元素:
          外轮廓    绿色    （crimp_border）
          内轮廓    棕色    （copper_strands）
          P3 / P4    红色圆点（P3 = 铜芯尖端 = 两个 V 槽之间的最高处，
                                P4 = 外层凹陷最低点 = 外轮廓凹腔最深处）
          P3P4 连线  红色粗线（支撑角所在直线）
          垂直中心线 黄色    （摆正后外轮廓最左/最右 X 均值处，原图上为斜线）
          角度文字: "alpha_w = xx.xx deg"，并按是否 ≤30° 用绿/红/黑色标注
    5. 图片保存到 output 目录（文件名 = JSON 名 + .png）

说明:
    - OpenCV putText 不支持中文，画布文字统一用英文避免乱码
    - 无法计算角度（无 V 型槽/无 P3/P4）的图片仍会输出轮廓图，标注 "N/A"
    - Windows 下 cv2.imread/imwrite 不支持中文路径，读写照片均走 np.fromfile /
      imencode 通道（实测踩坑）
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Windows 控制台默认 GBK 编码，统一 stdout/stderr 为 UTF-8 避免中文输出乱码
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# 保证直接运行时可导入 src 包
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_loader import load_all, read_embedded_image
from src.geometry_utils import _rotate_about, calculate_aw

# ---------------- 绘制样式（BGR 颜色） ----------------
COLOR_BORDER = (0, 180, 0)          # 外轮廓 绿色
COLOR_STRANDS = (42, 42, 165)       # 内轮廓 棕色
COLOR_P34 = (0, 0, 255)             # P3 / P4 红色
COLOR_SUPPORT = (0, 0, 255)         # P3P4 连线 红色粗线
COLOR_CENTERLINE = (0, 255, 255)    # 垂直中心线 黄色
COLOR_TEXT_PASS = (0, 140, 0)       # 合格文字 深绿
COLOR_TEXT_FAIL = (0, 0, 220)       # 不合格文字 红
COLOR_TEXT_NA = (0, 0, 0)           # 无法计算 黑
CANVAS_PAD = 60                     # 空白画布四周留白（像素）
FONT = cv2.FONT_HERSHEY_SIMPLEX
PASS_THRESHOLD_DEG = 30.0           # 合格判据（CLAUDE.md：0° ≤ αw ≤ 30°）


def _angle_text(aw: float | None) -> tuple[str, tuple]:
    """角度文字与颜色（按 ≤30° 合格判据着色）。"""
    if aw is None:
        return "alpha_w = N/A (no P3/P4)", COLOR_TEXT_NA
    color = COLOR_TEXT_PASS if aw <= PASS_THRESHOLD_DEG else COLOR_TEXT_FAIL
    return f"alpha_w = {aw:.2f} deg ({'PASS' if aw <= PASS_THRESHOLD_DEG else 'FAIL'})", color


def _draw_text_band(canvas: np.ndarray, text: str, color: tuple, band_h: int = 44) -> None:
    """图片顶部画半透明白色文字条 + 角度文字（原图上文字直接写会被背景干扰）。"""
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], band_h), (255, 255, 255), -1)
    cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)
    cv2.putText(canvas, text, (10, band_h - 12), FONT, 1.0, color, 2)


def _draw_p34_and_line(canvas: np.ndarray, p3, p4, label_scale: float = 0.6) -> None:
    """画 P3P4 红色粗线（支撑角所在直线）+ P3/P4 红色实心圆与标签。"""
    p3c, p4c = (tuple(np.round(p).astype(int)) for p in (p3, p4))
    cv2.line(canvas, p3c, p4c, COLOR_SUPPORT, 3)   # P3→P4 连线
    for tag, pt in (("P3", p3c), ("P4", p4c)):
        cv2.circle(canvas, pt, 8, COLOR_P34, -1)
        cv2.putText(canvas, tag, (pt[0] + 10, pt[1] - 8), FONT, label_scale, COLOR_P34, 2)


def draw_on_original(bg: np.ndarray, outer: np.ndarray, inner: np.ndarray,
                     aw: float | None, debug: dict) -> np.ndarray:
    """
    在原图上叠加绘制（标注照片核验模式）。
    P3/P4、中心线位于摆正坐标系，需逆旋转回原图坐标：R_vis(+ψ) 绕同一旋转中心。
    """
    canvas = bg.copy()
    # 轮廓直接按标注原坐标绘制
    cv2.polylines(canvas, [outer.astype(np.int32).reshape(-1, 1, 2)], True, COLOR_BORDER, 2)
    cv2.polylines(canvas, [inner.astype(np.int32).reshape(-1, 1, 2)], True, COLOR_STRANDS, 2)

    psi = float(debug["tilt_deg"])
    center = np.asarray(debug["center"], dtype=np.float64)

    def to_original(p: np.ndarray) -> np.ndarray:
        """摆正坐标系 → 原图坐标：绕旋转中心旋转 +ψ（_rotate_about 定义为旋转 -ψ，取负号还原）。"""
        return _rotate_about(np.asarray(p, dtype=np.float64), center, -psi)

    p3, p4 = debug["p3"], debug["p4"]
    if p3 is not None and p4 is not None:
        p3o, p4o = to_original(p3), to_original(p4)
        _draw_p34_and_line(canvas, p3o, p4o)

    # 垂直中心线：摆正坐标系中 x=cx 的竖线两端点，逆旋转回原图（原图上呈倾斜直线）
    cx = float(debug["centerline_x"])
    y_lo, y_hi = float(outer[:, 1].min() - 30), float(outer[:, 1].max() + 30)
    a = to_original(np.array([cx, y_lo]))
    b = to_original(np.array([cx, y_hi]))
    cv2.line(canvas, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)),
             COLOR_CENTERLINE, 2)

    text, color = _angle_text(aw)
    _draw_text_band(canvas, text, color)
    return canvas


def draw_on_blank(outer_a: np.ndarray, inner_a: np.ndarray, aw: float | None,
                  debug: dict) -> np.ndarray:
    """空白画布绘制摆正后的轮廓（无背景图时的回退模式）。"""
    p3, p4 = debug["p3"], debug["p4"]
    cx = debug["centerline_x"]

    # 画布：以摆正后轮廓的包围盒为基准，四周留白
    all_pts = np.vstack([outer_a, inner_a])
    x_min, y_min = all_pts.min(axis=0)
    x_max, y_max = all_pts.max(axis=0)
    canvas_w = int(np.ceil(x_max - x_min)) + 2 * CANVAS_PAD
    canvas_h = int(np.ceil(y_max - y_min)) + 2 * CANVAS_PAD
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)  # 白底
    offset = np.array([CANVAS_PAD - x_min, CANVAS_PAD - y_min])     # 点集 → 画布平移量

    def to_canvas(pts: np.ndarray) -> np.ndarray:
        return (pts + offset).astype(np.int32).reshape(-1, 1, 2)

    cv2.polylines(canvas, [to_canvas(outer_a)], True, COLOR_BORDER, 2)
    cv2.polylines(canvas, [to_canvas(inner_a)], True, COLOR_STRANDS, 2)

    # 垂直中心线（黄色竖线，贯穿画布）
    cx_canvas = int(round(cx + offset[0]))
    cv2.line(canvas, (cx_canvas, 0), (cx_canvas, canvas_h - 1), COLOR_CENTERLINE, 1)

    if p3 is not None and p4 is not None:
        _draw_p34_and_line(canvas, p3 + offset, p4 + offset, label_scale=0.5)

    text, color = _angle_text(aw)
    cv2.putText(canvas, text, (10, 30), FONT, 1.0, color, 2)
    return canvas


def draw_visualization(json_path: Path, outer: np.ndarray, inner: np.ndarray,
                       out_dir: Path, background_dir: Path | None = None
                       ) -> tuple[float | None, Path]:
    """
    计算并绘制单个端子的测量结果，保存 PNG。

    背景优先级：background_dir 下的同名 PNG 照片 > JSON 内嵌 imageData > 空白画布。
    返回 (alpha_w, 输出文件路径)；alpha_w 无法计算时为 None。
    """
    aw, debug = calculate_aw(outer, inner, return_debug=True)
    bg = None
    if background_dir is not None:
        bg_path = Path(background_dir) / f"{json_path.stem}.png"
        if bg_path.is_file():
            # cv2.imread 不支持中文路径，走 np.fromfile + imdecode 通道
            buf = np.fromfile(str(bg_path), dtype=np.uint8)
            bg = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bg is None:
        bg = read_embedded_image(json_path)
    if bg is not None:
        canvas = draw_on_original(bg, outer, inner, aw, debug)
    else:
        canvas = draw_on_blank(debug["outer_aligned"], debug["inner_aligned"], aw, debug)

    out_path = out_dir / f"{json_path.stem}.png"
    # 注意：cv2.imwrite 在 Windows 上无法写入含中文的文件路径（静默失败），
    # 改用 cv2.imencode 编码后用 pathlib 写字节，实测踩坑。
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {json_path.name}")
    out_path.write_bytes(buf.tobytes())
    return aw, out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="批量计算支撑角并可视化（Labelme JSON → PNG）")
    parser.add_argument("--input", default="data", help="Labelme JSON 目录（默认 data/）")
    parser.add_argument("--output", default="output", help="图片输出目录（默认 output/）")
    parser.add_argument("--background", default=None,
                        help="照片背景目录（按 JSON 同名 PNG 匹配，可选）")
    parser.add_argument("--files", default=None,
                        help="只处理指定 JSON 文件名（逗号分隔，可选）")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    background_dir = Path(args.background) if args.background else None

    results, errors = load_all(args.input)
    if not results:
        print(f"未在 {args.input} 加载到任何有效 JSON")
    for err in errors:
        print(f"跳过: {err}")

    if args.files:
        wanted = {f.strip() for f in args.files.split(",") if f.strip()}
        results = {k: v for k, v in results.items() if k in wanted}

    for name, (outer, inner) in results.items():
        try:
            aw, out_path = draw_visualization(
                Path(args.input) / name, outer, inner, out_dir, background_dir)
            if aw is None:
                print(f"{name}: alpha_w = N/A -> {out_path.name}")
            else:
                print(f"{name}: alpha_w = {aw:.2f} deg -> {out_path.name}")
        except Exception as e:  # 单文件失败不中断批处理
            print(f"{name}: 可视化失败: {e}")

    print(f"\n完成: 共处理 {len(results)} 个文件，图片输出至 {out_dir.resolve()}")


if __name__ == "__main__":
    main()

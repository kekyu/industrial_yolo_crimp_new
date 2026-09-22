# -*- coding: utf-8 -*-
"""
annotate_p3.py — 在照片上标注 P3/P4、P3P4 连线、支撑角与黄色中垂线

背景：用户核验流程专用脚本。old/ 下的 txt 样本对应：
    - 轮廓几何: new/labelme/{名}.json（Labelme 标注，crimp border + copper strands）
    - 照片背景: new/pred_vis/{名}.jpg（原始截面照片）

绘制内容（用户指定，其他一律不画）：
    P3           红色实心圆 + "P3" 标签（内轮廓两个 V 槽之间的最高处 = 铜芯尖端）
    P4           红色实心圆 + "P4" 标签（P3 上方的外轮廓的最凹陷处）
    P3P4 连线    红色粗线（支撑角所在直线）
    支撑角文字   顶部半透明白条 "alpha_w = xx.xx deg (PASS/FAIL)"，按 ≤30° 着色
    垂直中心线   黄色直线（摆正后外轮廓最左/最右 X 均值，原图上呈斜线）

用法:
    python annotate_p3.py
    python annotate_p3.py --txt-dir old --json-dir ../new/labelme \
                          --photo-dir ../new/pred_vis --output old
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")  # Windows 控制台 UTF-8，避免中文乱码
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_loader import load_contours
from src.geometry_utils import _rotate_about, calculate_aw

COLOR_P34 = (0, 0, 255)            # P3 / P4 红色（BGR）
COLOR_SUPPORT = (0, 0, 255)        # P3P4 连线 红色（BGR）
COLOR_CENTERLINE = (0, 255, 255)   # 垂直中心线 黄色（BGR）
COLOR_TEXT_PASS = (0, 140, 0)      # 合格文字 深绿
COLOR_TEXT_FAIL = (0, 0, 220)      # 不合格文字 红
FONT = cv2.FONT_HERSHEY_SIMPLEX
LINE_EXTEND = 30                   # 中垂线两端超出外轮廓的高度（像素）
PASS_THRESHOLD_DEG = 30.0          # 合格判据（CLAUDE.md：0° ≤ αw ≤ 30°）


def _draw_text_band(canvas: np.ndarray, text: str, color: tuple, band_h: int = 44) -> None:
    """图片顶部画半透明白色文字条 + 角度文字（原图上文字直接写会被背景干扰）。"""
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], band_h), (255, 255, 255), -1)
    cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)
    cv2.putText(canvas, text, (10, band_h - 12), FONT, 1.0, color, 2)


def annotate(json_path: Path, photo_path: Path, out_path: Path) -> tuple[bool, float | None]:
    """
    计算 P3/P4 与支撑角，在照片上绘制，保存 PNG。

    返回 (True, αw) = 成功标注 P3 与 P4；否则 (False, None)（几何定位失败，
    图仍会输出，只画中垂线）。
    """
    outer, inner = load_contours(json_path)
    aw, debug = calculate_aw(outer, inner, return_debug=True)

    # 读取照片背景（cv2.imread 不支持中文路径，走 np.fromfile + imdecode）
    buf = np.fromfile(str(photo_path), dtype=np.uint8)
    canvas = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if canvas is None:
        print(f"  照片读取失败: {photo_path}")
        return False, None

    # ---- 黄色中垂线：摆正坐标系 x=cx 的竖线，逆旋转回原图坐标 ----
    psi = float(debug["tilt_deg"])
    center = np.asarray(debug["center"], dtype=np.float64)

    def to_original(p: np.ndarray) -> np.ndarray:
        """摆正坐标系 → 原图坐标：绕旋转中心旋转 +ψ（_rotate_about 定义为旋转 -ψ）。"""
        return _rotate_about(np.asarray(p, dtype=np.float64), center, -psi)

    cx = float(debug["centerline_x"])
    y_lo = float(outer[:, 1].min() - LINE_EXTEND)
    y_hi = float(outer[:, 1].max() + LINE_EXTEND)
    a = to_original(np.array([cx, y_lo]))
    b = to_original(np.array([cx, y_hi]))
    cv2.line(canvas, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)),
             COLOR_CENTERLINE, 2)

    # ---- P3 / P4 + 连线 + 支撑角文字 ----
    p3, p4 = debug["p3"], debug["p4"]
    if p3 is not None and p4 is not None:
        p3o, p4o = to_original(p3), to_original(p4)
        p3c = tuple(np.round(p3o).astype(int))
        p4c = tuple(np.round(p4o).astype(int))
        cv2.line(canvas, p3c, p4c, COLOR_SUPPORT, 3)   # P3→P4 连线（支撑角所在直线）
        for tag, pt in (("P3", p3c), ("P4", p4c)):
            cv2.circle(canvas, pt, 8, COLOR_P34, -1)
            cv2.putText(canvas, tag, (pt[0] + 12, pt[1] - 8), FONT, 0.7, COLOR_P34, 2)
        verdict = "PASS" if aw <= PASS_THRESHOLD_DEG else "FAIL"
        color = COLOR_TEXT_PASS if aw <= PASS_THRESHOLD_DEG else COLOR_TEXT_FAIL
        _draw_text_band(canvas, f"alpha_w = {aw:.2f} deg ({verdict})", color)

    # cv2.imwrite 不支持中文路径，走 imencode + pathlib 写字节
    ok, out_buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {json_path.name}")
    out_path.write_bytes(out_buf.tobytes())
    return p3 is not None and p4 is not None, aw


def main() -> None:
    parser = argparse.ArgumentParser(description="照片上标注 P3/P4、连线、支撑角与黄色中垂线")
    parser.add_argument("--txt-dir", default="old", help="old 样本目录（枚举 txt 文件名用）")
    parser.add_argument("--json-dir", default="../new/labelme", help="Labelme JSON 目录")
    parser.add_argument("--photo-dir", default="../new/pred_vis", help="照片目录（jpg）")
    parser.add_argument("--output", default="old", help="标注图输出目录")
    args = parser.parse_args()

    txt_dir = Path(args.txt_dir)
    json_dir = Path(args.json_dir)
    photo_dir = Path(args.photo_dir)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    done = failed = 0
    for txt in sorted(txt_dir.glob("*.txt")):
        stem = txt.stem
        json_path = json_dir / f"{stem}.json"
        photo_path = photo_dir / f"{stem}.jpg"
        if not json_path.is_file() or not photo_path.is_file():
            print(f"{stem}: 缺少 JSON 或照片，跳过")
            continue
        try:
            ok, aw = annotate(json_path, photo_path, out_dir / f"{stem}.png")
            if ok:
                print(f"{stem}: P3/P4 已标注, alpha_w = {aw:.2f}° -> {stem}.png")
                done += 1
            else:
                print(f"{stem}: P3 或 P4 定位失败，仅画中垂线 -> {stem}.png")
                failed += 1
        except Exception as e:
            print(f"{stem}: 标注失败: {e}")
            failed += 1

    print(f"\n完成: 成功 {done}，失败/跳过 {failed}，输出至 {out_dir.resolve()}")


if __name__ == "__main__":
    main()

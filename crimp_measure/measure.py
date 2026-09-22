# -*- coding: utf-8 -*-
"""主流程：加载标注 -> 计算 CH/CWM -> 写 CSV 和核对图。

命令行用法：
    python measure.py                              # 跑 config 里的默认目录
    python measure.py --fmt yolo                   # 用 YOLO txt 输入
    python measure.py --scale 0.0042               # 额外输出毫米
    python measure.py --no-overlay                 # 不画核对图
"""
import argparse
import sys
from pathlib import Path

import config
import geometry
import loader
import overlay
import report

OVERLAY_DIRNAME = "overlay"
CSV_NAME = "result.csv"


def _blank_row(name, status):
    return {"sample": name, "cwm_px": "", "ch_px": "", "cwm_mm": "", "ch_mm": "",
            "angle_deg": "", "fill_ratio": "", "n_points": "", "status": status}


def _ok_row(sample, result, scale, status="ok"):
    row = {
        "sample": sample.name,
        "cwm_px": round(result.cwm, 2),
        "ch_px": round(result.ch, 2),
        "cwm_mm": "",
        "ch_mm": "",
        "angle_deg": round(result.angle_deg, 2),
        "fill_ratio": round(result.fill_ratio, 4),
        "n_points": result.n_points,
        "status": status,
    }
    if scale:
        # 从已经取整的像素值换算，保证 cwm_mm == round(cwm_px * scale, 3) 恒成立
        row["cwm_mm"] = round(row["cwm_px"] * scale, 3)
        row["ch_mm"] = round(row["ch_px"] * scale, 3)
    return row


def process_one(path, fmt, image_dir, labelme_dir, default_size, draw,
                out_dir, scale):
    """处理一个标注文件，返回一行结果。任何单样本失败都转成 status，不抛异常。"""
    name = Path(path).stem
    try:
        if fmt == "labelme":
            sample = loader.load_labelme(path, image_dir=image_dir)
        else:
            sample = loader.load_yolo_txt(path, image_dir=image_dir,
                                          labelme_dir=labelme_dir,
                                          image_size=default_size)
    except loader.SampleError as exc:
        return _blank_row(name, exc.status)

    try:
        result = geometry.measure_ch_cwm(sample.points)
    except geometry.GeometryError as exc:
        return _blank_row(name, exc.status)

    status = "ok"
    if draw:
        if sample.image_path is None:
            status = "no_overlay_image"
        else:
            out_png = Path(out_dir) / OVERLAY_DIRNAME / (sample.name + ".png")
            try:
                overlay.draw_overlay(sample.image_path, result, out_png,
                                     label=sample.name)
            except OSError:
                # 写图失败多半是文件被占用（资源管理器缩略图、杀毒扫描）。
                # 测量值已经算出来了，照常输出，只把图画不出来这件事记进 status。
                status = "overlay_write_failed"

    return _ok_row(sample, result, scale, status=status)


def run(input_paths, fmt, out_dir, image_dir=None, labelme_dir=None,
        default_size=None, draw=True, scale=None):
    """处理一批标注文件，写 CSV，返回结果行列表。"""
    rows = []
    for path in input_paths:
        rows.append(process_one(path, fmt, image_dir, labelme_dir,
                                default_size, draw, out_dir, scale))

    report.write_csv(rows, Path(out_dir) / CSV_NAME)
    return rows


def collect_inputs(input_dir, fmt):
    pattern = "*.json" if fmt == "labelme" else "*.txt"
    return sorted(Path(input_dir).glob(pattern))


def main(argv=None):
    parser = argparse.ArgumentParser(description="压接端子 CH/CWM 批处理")
    parser.add_argument("--input", default=None,
                        help="标注目录，默认用 config 里的设置")
    parser.add_argument("--fmt", choices=["labelme", "yolo"], default="labelme",
                        help="输入格式：labelme JSON 或 YOLO-seg txt")
    parser.add_argument("--out", default=None, help="输出目录")
    parser.add_argument("--scale", type=float, default=None,
                        help="像素转毫米系数（mm/px），不填则只输出像素")
    parser.add_argument("--no-overlay", action="store_true",
                        help="不生成核对图，只出 CSV")
    args = parser.parse_args(argv)

    if args.input:
        input_dir = Path(args.input)
    else:
        input_dir = config.LABELME_DIR if args.fmt == "labelme" else config.LABELS_DIR

    out_dir = Path(args.out) if args.out else config.OUT_DIR
    # yolo txt 没有图像尺寸，靠同名 labelme JSON 补齐
    labelme_dir = config.LABELME_DIR if args.fmt == "yolo" else None

    paths = collect_inputs(input_dir, args.fmt)
    if not paths:
        print("在 %s 里没找到 %s 文件，退出。" % (input_dir, args.fmt), file=sys.stderr)
        return 1

    scale = args.scale if args.scale is not None else config.DEFAULT_SCALE

    rows = run(input_paths=paths, fmt=args.fmt, out_dir=out_dir,
               image_dir=config.IMAGE_DIR, labelme_dir=labelme_dir,
               draw=not args.no_overlay, scale=scale)

    ok = sum(1 for r in rows if r["status"] in ("ok", "no_overlay_image"))
    print("处理 %d 个样本，成功 %d 个。" % (len(rows), ok))
    for r in rows:
        if r["status"] not in ("ok", "no_overlay_image"):
            print("  失败：%s -> %s" % (r["sample"], r["status"]))
    print("CSV: %s" % (out_dir / CSV_NAME))
    return 0


if __name__ == "__main__":
    sys.exit(main())

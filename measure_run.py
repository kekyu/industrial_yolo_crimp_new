# -*- coding: utf-8 -*-
"""测量步骤(独立于预测): 读预测产出的 labelme json, 算 Ch/Cw/αw 并出图、出表。

为什么单独一个文件夹:
    预测(YOLO 推理)和测量(几何计算)是两步, 测量要读预测产出的 labels。
    数据流(和 _ssh_predict.py 配合, 一个运行按钮自动跑完):

        new_images\\                         【① 预测输入: 原图放这里】
            ↓ YOLO 推理(远程 GPU / 本地 CPU 自动选)
        pred_download\\<MODE>\\labelme\\*.json   【中间产物: 测量读这里的 labels】
            ↓ 本脚本 measure_all 几何计算
        measure_output\                     【② 测量结果: 和预测文件夹分开】
            measure_vis\*.png               Ch/Cw/αw/La/Bt 标注图
            measure.csv                      mm 测量值 + bt_px/mm_per_pixel 标定留痕

单独运行(已经有 labelme json 时直接 Run 本文件即可, 不会重新推理)。
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(r'C:\IndustrialYOLO')
sys.path.insert(0, str(PROJECT / 'crimp_measure'))
sys.path.insert(0, str(PROJECT / 'supporting_angle' / 'src'))

import geometry
from measure_full import measure_all
from data_loader import (read_json_file, extract_points,
                         LABEL_BORDER, LABEL_STRANDS)

# ============ 路径配置(一般不用改, 跟着 MODE 走) ============
MODE = 'val'
LABELME_DIR = PROJECT / 'pred_download' / MODE / 'labelme'   # 测量读这里的 labels
# 底图用预测刚产出的 pred_vis(模型图, 只有掩膜没有几何线),
# 不用 new_images(原图)或 val核对图(已画过几何线, 会重影)
IMAGE_DIR = PROJECT / 'pred_download' / MODE / 'pred_vis'
OUT_DIR = PROJECT / 'measure_output'                         # 测量结果输出
# =========================================================

# ---------------- 绘制样式 (RGB) ----------------
COLOR_BORDER = (0, 180, 0)        # 外轮廓 crimp border  绿
COLOR_STRANDS = (42, 42, 165)     # 内轮廓 copper strands 棕
COLOR_RECT = (0, 220, 255)        # 最小外接矩形 黄
COLOR_CWM = (255, 0, 255)         # Cw 测量线 紫
COLOR_CH = (255, 170, 0)          # Ch 测量线 橙
COLOR_CH_CASE = (0, 0, 0)         # Ch 线黑描边
COLOR_AW = (255, 0, 0)            # αw 的 P3P4 线/点 红
COLOR_BT = (255, 255, 255)        # Bt(基材厚度) inner hit→lowest 白
COLOR_BT_CASE = (0, 0, 0)         # Bt 线黑描边
COLOR_TEXT = (255, 255, 255)
FONT_CANDIDATES = [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf']

# 长度项自 2026-09-30 起按每张图独立的 BT 标定输出 mm; αw 仍是度。
# bt_px / mm_per_pixel 两列留痕, 方便人工核对标定是否合理。
FIELDS = ['sample', 'ch_mm', 'cw_mm', 'aw_deg', 'la_mm',
          'bt_mm', 'bt_px', 'mm_per_pixel', 'status']
# 左上角文字与面板顺序
METRIC_ORDER = ['Ch', 'Cw', 'αw', 'La', 'Bt']


def _font(size=22):
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _find_image(stem, image_dir):
    """在预测目录找同名底图。优先 .jpg(YOLO 干净输出),
    .png 放最后(pred_vis 里混入的 png 可能是旧几何标注图)。"""
    for ext in ('.jpg', '.jpeg', '.png', '.bmp'):
        cand = Path(image_dir) / (stem + ext)
        if cand.is_file():
            return cand
    return None


def _line(draw, seg, color, width):
    draw.line([tuple(seg[0]), tuple(seg[1])], fill=color, width=width)


def _measure(outer, inner):
    """返回 (Ch, Cw, αw, La, Bt) 五项 dict; inner 缺失时 αw/La/Bt 降级 None。"""
    if inner is not None:
        measures = {m['name']: m for m in measure_all(outer, inner)}
        rect = geometry.measure_ch_cwm(outer).rect
    else:
        # 只检出边框、没检出铜丝: Ch/Cw 仍能算(像素), αw/La/Bt 留空
        r = geometry.measure_ch_cwm(outer)
        rect = r.rect
        measures = {
            'Ch': {'value': round(r.ch, 2), 'unit': 'px', 'line': rect.ch_line},
            'Cw': {'value': round(r.cwm, 2), 'unit': 'px', 'line': rect.cwm_line},
            'αw': {'value': None, 'unit': 'deg', 'line': None},
            'La': {'value': None, 'unit': 'px', 'line': None},
            'Bt': {'value': None, 'unit': 'mm', 'line': None,
                   'bt_px': None, 'mm_per_pixel': None},
        }
    return measures, rect


def draw_one(stem, outer, inner, image_path, out_path, canvas_size):
    """算参数 + 画融合标注图, 保存 PNG, 返回五项 dict。"""
    measures, rect = _measure(outer, inner)

    # 底图: 有原图就用原图, 否则按 json 尺寸建白底
    if image_path is not None:
        img = Image.open(image_path).convert('RGB')
    else:
        w = int(canvas_size[0] or 1280)
        h = int(canvas_size[1] or 960)
        img = Image.new('RGB', (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # 外/内轮廓
    draw.line([tuple(p) for p in outer] + [tuple(outer[0])],
              fill=COLOR_BORDER, width=2)
    if inner is not None:
        draw.line([tuple(p) for p in inner] + [tuple(inner[0])],
                  fill=COLOR_STRANDS, width=2)
    # 最小外接矩形
    corners = rect.corners
    draw.line([tuple(p) for p in corners] + [tuple(corners[0])],
              fill=COLOR_RECT, width=3)
    # Cw 线(紫), Ch 线(黑描边+橙芯)
    _line(draw, rect.cwm_line, COLOR_CWM, 3)
    _line(draw, rect.ch_line, COLOR_CH_CASE, 7)
    _line(draw, rect.ch_line, COLOR_CH, 3)
    # αw 的 P3P4 红线 + P3/P4 红点
    aw_line = measures['αw']['line']
    if aw_line is not None:
        _line(draw, aw_line, COLOR_AW, 3)
        for pt in aw_line:
            r = 6
            draw.ellipse([pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r],
                         fill=COLOR_AW)
    # Bt 线(黑描边+白芯): inner hit → lowest, 沿 CH 测量方向
    bt_line = measures['Bt'].get('line')
    if bt_line is not None:
        _line(draw, bt_line, COLOR_BT_CASE, 7)
        _line(draw, bt_line, COLOR_BT, 3)
        for pt in bt_line:
            r = 5
            draw.ellipse([pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r],
                         fill=COLOR_BT, outline=COLOR_BT_CASE, width=2)

    # 左上角数值文字(黑描边保证任何底色都看得清), 单位跟随每项指标
    font = _font()
    text_rows = [stem]
    for name in METRIC_ORDER:
        m = measures[name]
        val = m['value']
        text_rows.append(f'{name} = {val} {m["unit"]}' if val is not None
                         else f'{name} = N/A')
    bt_scale = measures['Bt'].get('mm_per_pixel')
    if bt_scale:
        text_rows.append(f'scale = {bt_scale:.6f} mm/px')
    for i, text in enumerate(text_rows):
        draw.text((12, 10 + i * 26), text, fill=COLOR_TEXT, font=font,
                  stroke_width=3, stroke_fill=(0, 0, 0))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return measures


def run_measure(labelme_dir=LABELME_DIR, image_dir=IMAGE_DIR, out_dir=OUT_DIR,
                verbose=True):
    """批量测量: labelme json → 标注图 + CSV。返回输出目录。"""
    labelme_dir = Path(labelme_dir)
    json_files = sorted(labelme_dir.glob('*.json'))
    if not json_files:
        raise SystemExit(
            f'!! 测量失败: {labelme_dir} 里没有 json。\n'
            f'   先运行 _ssh_predict.py 推理产出 labels, 再跑测量。')

    vis_dir = Path(out_dir) / 'measure_vis'
    import shutil
    shutil.rmtree(vis_dir, ignore_errors=True)   # 清掉上次标注图, 只保留本次结果
    rows = []
    n_ok = 0

    def blank_row(stem, status):
        return {'sample': stem, 'ch_mm': '', 'cw_mm': '', 'aw_deg': '',
                'la_mm': '', 'bt_mm': '', 'bt_px': '', 'mm_per_pixel': '',
                'status': status}

    for jf in json_files:
        stem = jf.stem
        row = {'sample': stem}
        try:
            data = read_json_file(jf)
            shapes = data['shapes']
            outer = extract_points(shapes, LABEL_BORDER)
            if outer is None:
                # 外轮廓是测量 Ch/Cw 的必需项, 没有就只能跳过
                row = blank_row(stem, 'missing_crimp_border')
            else:
                inner = extract_points(shapes, LABEL_STRANDS)
                image_path = _find_image(stem, image_dir)
                out_png = vis_dir / f'{stem}.png'
                measures = draw_one(
                    stem, outer, inner, image_path, out_png,
                    canvas_size=(data.get('imageWidth'), data.get('imageHeight')))
                aw = measures['αw']['value']
                # 长度列只在成功标定为毫米时填(降级像素时留空, 避免单位错位)
                mm_cell = lambda key: (measures[key]['value']
                                       if measures[key]['unit'] == 'mm'
                                       and measures[key]['value'] is not None else '')
                bt = measures['Bt']
                row.update(
                    ch_mm=mm_cell('Ch'), cw_mm=mm_cell('Cw'),
                    aw_deg=aw if aw is not None else '',
                    la_mm=mm_cell('La'),
                    bt_mm=bt['value'] if bt.get('unit') == 'mm'
                    and bt['value'] is not None else '',
                    bt_px=bt.get('bt_px') or '',
                    mm_per_pixel=bt.get('mm_per_pixel') or '',
                    status='ok' if inner is not None else 'ok_no_strands')
                n_ok += 1
                if verbose:
                    print(f'  · {stem}: Ch={row["ch_mm"]}mm Cw={row["cw_mm"]}mm '
                          f'Bt={row["bt_px"]}px αw='
                          f'{row["aw_deg"] if row["aw_deg"] != "" else "N/A"}')
        except Exception as e:
            status = getattr(e, 'status', None) or type(e).__name__
            row = blank_row(stem, status)
            if verbose:
                print(f'  · {stem}: 测量失败({status})')
        rows.append(row)

    # CSV(utf-8-sig 让 Excel 双击不乱码)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    csv_path = Path(out_dir) / 'measure.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    if verbose:
        print(f'\n[measure] 共 {len(rows)} 张, 成功 {n_ok} 张')
        print(f'[measure] 标注图: {vis_dir}')
        print(f'[measure] 数值表: {csv_path}')
    return out_dir


if __name__ == '__main__':
    run_measure()

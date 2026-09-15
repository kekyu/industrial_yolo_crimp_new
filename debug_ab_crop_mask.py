# -*- coding: utf-8 -*-
"""A/B 定位实验: process_mask() 内 crop_mask() 前后各 dump 一次原始 mask(不做任何处理)。

背景:
  DUMP_MASKS 导出的 r.masks.data 已确认「process_mask 之后」的原始 mask 上存在规律性
  水平/竖直线(台阶伪影)。本实验把观察点插进 process_mask() 内部, 回答:
    这些线是 crop_mask() 之前就存在(即来自 proto 网格上采样 + 二值化),
    还是 crop_mask() 之后才产生(即矩形裁剪把 mask 边界截成水平/竖直线)?

方法(运行时 monkeypatch, 不改库、不改模型、不改权重、不改 imgsz、不改 interpolation):
  把 ultralytics.utils.ops.crop_mask 包一层, 在原函数调用前后各保存一次 mask:
    RAW_BEFORE_CROP : crop_mask() 之前的 mask
    RAW_AFTER_CROP  : crop_mask() 之后的 mask
  远程环境是 ultralytics 8.3.0(本脚本会打印实际版本), 它的 process_mask 流程与 8.4.140 相反:
    8.3.0(远程实际): proto logits(256x192) -> crop_mask 先裁剪(proto 分辨率) -> 双线性上采样 x4 -> gt(0) 二值化
    8.4.140(本地)  : proto logits -> 双线性上采样 -> gt(0) -> crop_mask 后裁剪  (#24272 之后的顺序)
  所以本实验两张 dump 都是 256x192 的 proto 网格分辨率; "crop 矩形 xyxy" 是缩到网格上的 bbox。

已跑出的结论(2026-09-15, val 集 6 组对比全部一致):
  1) AFTER 与「BEFORE 按 crop 矩形截窗」逐像素相同 -> crop_mask 对二值场就是纯矩形截窗;
  2) 台阶结构(H/V/45° 线段)在 BEFORE 里就完整存在(轮廓 100% 由 H/V/45° 组成, 其他方向 0%);
  3) crop 只额外贡献沿 bbox 矩形的直边: AFTER 轮廓落在矩形四边线上的比例 0%~16.5%,
     最终 mask 里 >=4px 的长 H/V 段只有 13%~33% 落在 4x 矩形边线上。
  => 规则性水平/竖直线在 crop_mask() 之前就存在, 源头是 proto 网格(imgsz/4)量化本身。

对照关系:
  RAW_AFTER_CROP 是 proto 分辨率的裁剪结果; 而 predict_yolo11_seg.py 里 DUMP_MASKS 导出的
  _p1_* 图是「crop -> 上采样 -> 二值化」之后的最终 mask(768x1024), 两者不是同一时点,
  不要直接逐像素比, 要按 4x 缩放比对着看。

用法(远程 AutoDL, 和 predict_yolo11_seg.py 同环境):
  python debug_ab_crop_mask.py [输入目录] [输出目录] [置信度] [最多处理张数]
  第 4 个参数传 all = 处理全部。
"""
import os
import sys

import numpy as np

# ==================== 配置区 ====================
WEIGHTS = '/root/autodl-tmp/crimp/yolo_dataset/runs/crimp_seg_v1/weights/best.pt'
INPUT_DIR = '/root/autodl-tmp/crimp/yolo_dataset/images/val'
OUTPUT_DIR = '/root/autodl-tmp/crimp/ab_crop_dump'
CONF = 0.5
IMGSZ = 1024    # 与 predict_yolo11_seg.py 保持一致
CLASS_NAMES = {0: 'copper strands', 1: 'crimp border'}
LIMIT = None    # 默认跑全部; 想只看前几张改成 3
# ================================================


def dump_png(m, path):
    """诊断: 把 0/1 mask 原样存成黑白 PNG(0->黑, 1->白)。不阈值、不缩放、不滤波。"""
    import cv2
    if m.dtype != np.uint8 or m.max() > 1:
        m = (m > 0).astype(np.uint8)   # 这个时点理论上就是 uint8 0/1; 兜底二值化
    ok, buf = cv2.imencode('.png', (m * 255).astype(np.uint8))
    if ok:
        buf.tofile(path)


# ---- monkeypatch crop_mask ----
# 只影响 ops 模块内的 process_mask/process_mask_native(模块全局查找);
# loss.py 在 import 时已持有原函数引用, 训练路径不受影响。
from ultralytics.utils import ops as _ops

_orig_crop_mask = _ops.crop_mask
_AB = {'stem': None, 'out': None, 'log': []}   # 每张图推理前设置 stem/out; log 收集本次调用记录


def _patched_crop_mask(masks, boxes):
    stem, out = _AB['stem'], _AB['out']
    n = masks.shape[0]
    lb = boxes.detach().cpu().numpy()                    # letterbox xyxy
    before = masks.detach().cpu().contiguous().numpy()   # 先拷贝: 原函数会原地修改 masks
    entries = [{'i': i, 'letterbox_xyxy': [round(float(v), 1) for v in lb[i]]} for i in range(n)]
    if out is not None:
        for i in range(n):
            dump_png(before[i], os.path.join(out, f'{stem}_i{i}_RAW_BEFORE_CROP.png'))
    res = _orig_crop_mask(masks, boxes)
    after = res.detach().cpu().contiguous().numpy()      # res 与 masks 是同一对象(已原地裁剪)
    for i in range(n):
        entries[i]['after_nonzero'] = bool(after[i].any())
        if out is not None:
            dump_png(after[i], os.path.join(out, f'{stem}_i{i}_RAW_AFTER_CROP.png'))
    _AB['log'].append({'stem': stem, 'mask_h': int(masks.shape[1]), 'mask_w': int(masks.shape[2]),
                       'entries': entries})
    return res


_ops.crop_mask = _patched_crop_mask


def run():
    import torch
    import ultralytics
    from ultralytics import YOLO

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    _AB['out'] = OUTPUT_DIR
    model = YOLO(WEIGHTS)
    files = sorted(f for f in os.listdir(INPUT_DIR)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')))
    if len(files) == 0:
        raise SystemExit(f'!! {INPUT_DIR} 里没有图片')
    if LIMIT:
        files = files[:LIMIT]
    print(f'· A/B 实验: {len(files)} 张图, imgsz={IMGSZ}, conf={CONF}')
    print(f'  ultralytics {ultralytics.__version__}, torch {torch.__version__}')
    print(f'  插桩位置: {_ops.__file__} (crop_mask 被包了一层, 库文件本身未改动)')
    lines = [f'ultralytics {ultralytics.__version__}  torch {torch.__version__}  imgsz={IMGSZ}  conf={CONF}']

    for fn in files:
        p = os.path.join(INPUT_DIR, fn)
        stem = os.path.splitext(fn)[0]
        _AB['stem'] = stem
        _AB['log'] = []
        r = model.predict(source=p, conf=CONF, imgsz=IMGSZ, verbose=False)[0]
        print(f'\n=== {fn}  原图 {r.orig_shape[1]}x{r.orig_shape[0]}')
        lines.append(f'\n=== {fn}  原图 {r.orig_shape[1]}x{r.orig_shape[0]}')
        if not _AB['log']:
            print('  (crop_mask 未被调用: 无检出)')
            lines.append('  (crop_mask 未被调用: 无检出)')
            continue
        if len(_AB['log']) > 1:
            print(f'  [!] crop_mask 被调用了 {len(_AB["log"])} 次(预期 1 次)')
        for call in _AB['log']:
            print(f'  mask 尺寸(crop_mask 时): {call["mask_w"]}x{call["mask_h"]} (8.3.0 = proto 网格, PNG 像素)')
            lines.append(f'  mask 尺寸(crop_mask 时): {call["mask_w"]}x{call["mask_h"]} (8.3.0 = proto 网格, PNG 像素)')
            entries = call['entries']
            survivors = [e for e in entries if e['after_nonzero']]
            n_res = len(r.masks) if r.masks is not None else 0
            if n_res and len(survivors) != n_res:
                print(f'  [!] crop 后非空 {len(survivors)} 个 vs results 保留 {n_res} 个, 下标按序对齐')
                lines.append(f'  [!] crop 后非空 {len(survivors)} 个 vs results 保留 {n_res} 个, 下标按序对齐')
            n_det = max(len(r.boxes) if r.boxes is not None else 0, len(survivors))
            for j in range(n_det):
                e = survivors[j] if j < len(survivors) else entries[j]
                i = e['i']
                if r.boxes is not None and j < len(r.boxes):
                    xy = r.boxes.xyxy[j].cpu().numpy()
                    cls, cf = int(r.boxes.cls[j]), float(r.boxes.conf[j])
                    tag = f'{CLASS_NAMES.get(cls, cls)} conf={cf:.2f}'
                    orig = f'({xy[0]:.1f}, {xy[1]:.1f}, {xy[2]:.1f}, {xy[3]:.1f})'
                else:
                    tag, orig = '?', '?'
                lb = f'({e["letterbox_xyxy"][0]}, {e["letterbox_xyxy"][1]}, ' \
                     f'{e["letterbox_xyxy"][2]}, {e["letterbox_xyxy"][3]})'
                print(f'  det j={j} (crop_mask 内 index i={i})  {tag}')
                print(f'    原图   xyxy = {orig}')
                print(f'    crop 矩形 xyxy = {lb}  <- proto 网格坐标, 直接对 PNG 像素, crop_mask 沿此矩形清零')
                print(f'    {stem}_i{i}_RAW_BEFORE_CROP.png / {stem}_i{i}_RAW_AFTER_CROP.png')
                lines.append(f'  det j={j} (crop_mask 内 i={i})  {tag}  原图xyxy={orig}  crop矩形_xyxy={lb}')

    with open(os.path.join(OUTPUT_DIR, 'ab_log.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    n_png = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.png')])
    print(f'\n· A/B dump 完成: {n_png} 张 PNG + ab_log.txt, 存在 {OUTPUT_DIR}/')
    print('  比较方法: 同一张图的 *_i0_RAW_BEFORE_CROP.png 与 *_i0_RAW_AFTER_CROP.png 并排看;')
    print('  已确认(2026-09-15): 台阶在 BEFORE 里就存在, crop 只额外加沿 bbox 矩形的直边。')


def main():
    global INPUT_DIR, OUTPUT_DIR, CONF, LIMIT
    if len(sys.argv) > 1:
        INPUT_DIR = sys.argv[1]
    if len(sys.argv) > 2:
        OUTPUT_DIR = sys.argv[2]
    if len(sys.argv) > 3:
        CONF = float(sys.argv[3])
    if len(sys.argv) > 4:
        LIMIT = None if sys.argv[4].lower() == 'all' else int(sys.argv[4])
    run()


if __name__ == '__main__':
    main()

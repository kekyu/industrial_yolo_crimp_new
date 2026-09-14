# -*- coding: utf-8 -*-
"""诊断脚本 1: 分析预测导出的 LabelMe 多边形几何特征。

统计每个多边形的线段:
  - 严格水平 (dy==0) / 严格竖直 (dx==0) / 对角 的占比
  - 步长(线段长度)分布, 特别是水平/竖直线段的长度
若步长集中在 ~4px(imgsz=1024 → 网格 256) 或 ~3.2px(imgsz=1280 → 网格 320),
说明量化发生在 proto 网格(imgsz/4)那一级; 若全部是 1px 阶梯, 则量化在全分辨率。
"""
import json
import os
from collections import Counter

LABELME_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'pred_download', 'val', 'labelme')

h_count = v_count = d_count = 0
h_len = Counter()   # 水平线段长度分布
v_len = Counter()   # 竖直线段长度分布
d_len = Counter()   # 对角线段长度分布
runs = []           # 连续同向(run)长度, 单位 px
total_pts = 0

for fn in sorted(os.listdir(LABELME_DIR)):
    if not fn.endswith('.json'):
        continue
    with open(os.path.join(LABELME_DIR, fn), encoding='utf-8') as f:
        d = json.load(f)
    for shape in d['shapes']:
        pts = shape['points']
        n = len(pts)
        if n < 3:
            continue
        total_pts += n
        run = 1
        prev = None
        for i in range(n):          # 多边形闭合: 最后一点连回第一点
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            if dy < 1e-9:           # 严格水平
                h_count += 1
                h_len[round(dx)] += 1
                cur = 'h'
            elif dx < 1e-9:         # 严格竖直
                v_count += 1
                v_len[round(dy)] += 1
                cur = 'v'
            else:
                d_count += 1
                d_len[round(dx), round(dy)] += 1
                cur = 'd'
            if prev is None:
                prev = cur
            elif cur == prev:
                run += 1
            else:
                runs.append(run)
                run = 1
                prev = cur
        runs.append(run)

tot = h_count + v_count + d_count
print(f'总线段数: {tot}  总点数: {total_pts}')
print(f'水平: {h_count} ({h_count/tot:.1%})  竖直: {v_count} ({v_count/tot:.1%})  '
      f'对角: {d_count} ({d_count/tot:.1%})')
print()
print('水平线段长度分布 (前 12):', h_len.most_common(12))
print('竖直线段长度分布 (前 12):', v_len.most_common(12))
print('对角线段 (dx,dy) 分布 (前 12):', d_len.most_common(12))
print()
print('连续同向 run 长度分布 (前 12):', Counter(runs).most_common(12))
print('run 总个数:', len(runs), ' 平均 run 长度:', sum(runs) / len(runs))

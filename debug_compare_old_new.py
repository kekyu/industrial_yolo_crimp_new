# -*- coding: utf-8 -*-
"""A/B 对比: 旧版(台阶)导出 vs 新版(ROI 重推理+平滑)导出的多边形几何统计"""
import json
import os
from collections import Counter

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pred_download', 'val', 'labelme')

# 旧版跑的 11 张(2026-09-10, 当前 val 划分里已没有, 属残留)
OLD = {'1.27.911915.母2 4# B', '1.28  911915公2  2#', '1.28 902803公1自动机7#',
       '1.28 902803公2自动机7#', '1.28 911915公2自动机 自动机7#', '1.28 913462公1自动机6#',
       '1.28 913463公1自动机6#', '1.30 907145公1自动机7#', '1.30 911853公2自动机7#',
       '1.30 913143母2自动机5#B', '1.30.51568.母1 4#'}
# 今天新版跑的 19 张(远程推理日志)
NEW = {'1.24.908537母1  2# - 副本', '1.24.908537母1  2#', '1.24.914944  6#藏针2',
       '1.26 21133母2自动机4#B', '1.26 900060母1自动机5#', '1.26 900562R母2自动机2#B',
       '1.26 912619母1自动机全包结构3#', '1.26 912619母2自动机全包结构3#', '1.26 912832母1自动机全包结构3#',
       '1.26.908819.母2 B', '1.27.908820.母2 2#', '1.28   907990  弯1',
       '1.29.907776.公1 2#', '1.30  907666  公2   #7', '1.30 901298母1自动机5#',
       '1.30 911853母1自动机全包结构8#', '1.30 913338藏针母1B', '1.30 914659弯1',
       '1.30.900622公1 R 4#'}


def analyze(stems, title):
    h = v = d45 = d_other = 0
    h_len, v_len, d45_len, dother_len = Counter(), Counter(), Counter(), Counter()
    n_shapes = n_pts = 0
    max_len = 0
    for fn in sorted(os.listdir(D)):
        stem = os.path.splitext(fn)[0]
        if stem not in stems:
            continue
        j = json.load(open(os.path.join(D, fn), encoding='utf-8'))
        for s in j['shapes']:
            pts = s['points']
            n = len(pts)
            n_shapes += 1
            n_pts += n
            for i in range(n):
                x1, y1 = pts[i]
                x2, y2 = pts[(i + 1) % n]
                dx, dy = abs(x2 - x1), abs(y2 - y1)
                L = max(dx, dy)
                max_len = max(max_len, L)
                if dy < 1e-9:
                    h += 1; h_len[round(dx)] += 1
                elif dx < 1e-9:
                    v += 1; v_len[round(dy)] += 1
                elif abs(dx - dy) < 1e-9:
                    d45 += 1; d45_len[round(dx)] += 1
                else:
                    d_other += 1; dother_len[round(dx), round(dy)] += 1
    tot = h + v + d45 + d_other
    print(f'[{title}] {n_shapes} 个多边形, 平均 {n_pts/max(n_shapes,1):.0f} 点/个')
    print(f'  线段 {tot}: 水平 {h/tot:.1%}  竖直 {v/tot:.1%}  45°对角 {d45/tot:.1%}  '
          f'非45°斜线 {d_other/tot:.1%}')
    print(f'  非45°斜率种类: {len(dother_len)}  例: {dother_len.most_common(6)}')
    print(f'  最长单段: {max_len:.0f}px')


analyze(OLD, '旧版 11 张(台阶)')
print()
analyze(NEW, '新版 19 张(ROI+平滑)')

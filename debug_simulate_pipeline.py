# -*- coding: utf-8 -*-
"""诊断脚本 2: 复现 ultralytics mask 流水线, 验证 H/V/45° 伪影是机制性的, 与模型学习无关。

复现流程(与 ultralytics 8.4.140 的 process_mask + Masks.xy 完全一致):
  平滑 GT 多边形 -> 1027x770 二值 mask
  -> letterbox 到 1024x768
  -> 模拟 proto 网格: 缩到 256x192 (imgsz/4) -> 二值化(高置信度模型的输出是饱和的)
  -> 双线性放大回 1024x768 -> 阈值 0.5
  -> cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)
  -> 坐标缩放回原图 1027x770
然后统计线段方向/长度分布, 与 pred_download 里的实际模型导出对比。
"""
import cv2
import numpy as np
from collections import Counter

W, H = 1027, 770            # 原图
LETTER = (1024, 768)        # letterbox (imgsz=1024)
PROTO = (256, 192)          # proto 网格 = imgsz/4


def make_gt_mask():
    """合成一个和压接端子类似的平滑形状: 圆角矩形 + 椭圆股线区"""
    img = np.zeros((H, W), np.uint8)
    # 圆角矩形(压接边框外轮廓): 平滑椭圆端头
    cv2.ellipse(img, (430, 385), (260, 130), 0, -90, 90, 255, -1)
    cv2.ellipse(img, (670, 385), (260, 130), 0, 90, 270, 255, -1)
    cv2.rectangle(img, (170, 385), (930, 385), 255, -1)   # 中间连接
    # 股线区: 一个平滑椭圆
    cv2.ellipse(img, (560, 420), (220, 60), 0, 0, 360, 255, -1)
    return img


def letterbox(mask):
    gain = min(LETTER[0] / W, LETTER[1] / H)
    new_w, new_h = round(W * gain), round(H * gain)
    resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((LETTER[1], LETTER[0]), np.uint8)
    x0, y0 = (LETTER[0] - new_w) // 2, (LETTER[1] - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas, gain, (x0, y0)


def pipeline_contours(mask_letter):
    """proto 网格量化 -> 双线性上采样 -> 阈值 -> findContours -> 缩放回原图坐标"""
    low = cv2.resize(mask_letter, PROTO, interpolation=cv2.INTER_LINEAR)
    low_bin = (low > 127).astype(np.uint8) * 255      # 模拟模型输出的饱和二值 mask
    up = cv2.resize(low_bin, LETTER, interpolation=cv2.INTER_LINEAR)
    up_bin = (up > 127).astype(np.uint8)
    cnts, _ = cv2.findContours(up_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segs = []
    for c in cnts:
        c = c.reshape(-1, 2).astype(np.float64)
        c[:, 0] = (c[:, 0] - pad[0]) / gain           # letterbox 坐标 -> 原图坐标
        c[:, 1] = (c[:, 1] - pad[1]) / gain
        segs.append(c)
    return segs


def stats(segs, title):
    h = v = d = 0
    h_len, v_len, d_len = Counter(), Counter(), Counter()
    for c in segs:
        n = len(c)
        for i in range(n):
            x1, y1 = c[i]
            x2, y2 = c[(i + 1) % n]
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            if dy < 1e-9:
                h += 1; h_len[round(dx)] += 1
            elif dx < 1e-9:
                v += 1; v_len[round(dy)] += 1
            else:
                d += 1; d_len[round(dx), round(dy)] += 1
    tot = h + v + d
    print(f'[{title}] 线段 {tot}: 水平 {h/tot:.1%}  竖直 {v/tot:.1%}  对角 {d/tot:.1%}')
    print(f'  水平长度前8: {h_len.most_common(8)}')
    print(f'  对角前8:     {d_len.most_common(8)}')


def chaikin(pts, iters=2):
    pts = np.asarray(pts, dtype=np.float64)
    for _ in range(iters):
        n = len(pts)
        q = 0.75 * pts + 0.25 * np.roll(pts, -1, axis=0)
        r = 0.25 * pts + 0.75 * np.roll(pts, -1, axis=0)
        pts = np.stack([q, r], axis=1).reshape(-1, 2)
    return pts


def deviation(poly, gt_mask):
    """poly 各顶点到 GT mask 轮廓的平均/最大距离(像素)"""
    if len(poly) == 0:
        return float('nan'), float('nan')
    cnts, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ds = []
    for c in cnts:
        c = c.reshape(-1, 2)
        for p in poly[:: max(1, len(poly) // 2000)]:
            ds.append(abs(cv2.pointPolygonTest(c, tuple(p), True)))
    return float(np.mean(ds)), float(np.max(ds))


if __name__ == '__main__':
    gt = make_gt_mask()
    m_letter, gain, pad = letterbox(gt)
    segs = pipeline_contours(m_letter)

    # 对照组: 不经过 proto 网格, 直接在全分辨率 GT mask 上找轮廓(平滑曲线应有的样子)
    cnts, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segs_direct = [c.reshape(-1, 2).astype(np.float64) for c in cnts]

    print('=== 实际模型导出(pred_download) ===')
    print('  水平 32.2%  竖直 19.0%  对角 48.8%  (对角线全部是精确 45°)')
    print()
    stats(segs, '合成数据复现流水线')
    stats(segs_direct, '对照组: 平滑轮廓直接找边')

    for c in segs:
        mean_d, max_d = deviation(c, gt)
        print(f'\n流水线提取的多边形 vs GT 轮廓: 平均偏差 {mean_d:.2f}px, 最大偏差 {max_d:.2f}px')
        smooth = chaikin(c, 2)
        mean_s, max_s = deviation(smooth, gt)
        print(f'Chaikin 平滑 2 次后:          平均偏差 {mean_s:.2f}px, 最大偏差 {max_s:.2f}px')

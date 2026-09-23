# -*- coding: utf-8 -*-
"""CrimpVision · 用训练好的 YOLO11-seg 给新图自动标注(预标注)

用途:训练完成后,把没标过的新图扔给模型,它自动画出
     铜导体股线(copper strands)和压接边框(crimp border),
     并导出 LabelMe json —— 你在 LabelMe 里只需检查微调,
     不用从零标。这就是 PRD 里"回流训练"的数据来源。

2026-09 台阶伪影修复(预测轮廓出现规律水平/竖直直线段):
  根因:YOLO11-seg 的 mask 实际分辨率是 proto 网格 = imgsz/4
       (1024 输入时整图仅 256x192, 每格约 4 个原图像素),
       边界在这个网格上被量化成台阶, 之后无论如何上采样都变不回光滑曲线。
  本脚本做了两件事缓解:
    1) REFINE=True 两段式推理: 全图检测 -> 按 bbox 外扩裁剪 ROI -> 1024 重推理。
       目标在 ROI 里占据更多 proto 格, 台阶幅度约缩小一半(±2px -> ±1px)。
    2) 导出的多边形先做 Chaikin 平滑(SMOOTH_ITERS=2), 把剩余台阶棱角磨圆。
  两段式推理比原来慢(每张图多推理 1~3 个小图), 可用 REFINE 开关。
  还想更细: 调大 REFINE_PAD, 或 IMGSZ 改 1280/1536。

在 PyCharm 里怎么跑(远程 AutoDL, 和训练同环境):
  一键方式: 直接 Run _ssh_predict.py —— 自动上传本文件、远程运行、
            再把结果下载回本地 C:\\IndustrialYOLO\\pred_download\\ 下(推荐)。
  手动方式:
    1. 把没标过的新图传到 INPUT_DIR(和训练时传数据一样的方法)
    2. Run 本文件
    3. 产物:
       - OUTPUT_DIR/pred_vis/  模型在新图上画出的线条(红=股线, 绿=边框, 带置信度)
       - OUTPUT_DIR/labelme/   LabelMe 格式 json(导入 LabelMe 微调)
       - OUTPUT_DIR/labels/    后处理过的 YOLO-seg txt(平滑多边形, 可直接并入训练集 labels/)

想先看模型在验证集的表现(训练时没见过的图),把 INPUT_DIR 改成:
  '/root/autodl-tmp/crimp/yolo_dataset/images/val'
前提:WEIGHTS 指向的 best.pt 已训练出来, 否则会报错。

也可以命令行传参覆盖: python predict_yolo11_seg.py [输入目录] [输出目录] [置信度]
"""
import json
import os
import shutil
import sys

import numpy as np

# ==================== 配置区(只需要改这里)====================
WEIGHTS = '/root/autodl-tmp/crimp/yolo_dataset/runs/crimp_seg_v1/weights/best.pt'
INPUT_DIR  = '/root/autodl-tmp/crimp/new_images'   # 没标过的新图放这里
OUTPUT_DIR = '/root/autodl-tmp/crimp/pred_output'  # 结果都输出到这
CONF  = 0.5     # 置信度阈值: 实测 0.25 每张出 3~9 个重叠假框, 0.5 干净很多; 还是乱就再调高
IMGSZ = 1024    # 和训练保持一致
EXPORT_LABELME = True   # True = 同时导出 LabelMe json, 导入 labelme 人工微调
EXPORT_YOLO_SEG = True  # True = 同时导出后处理过的 YOLO-seg txt(平滑多边形), 可直接并入训练集 labels/
CLASS_NAMES = {0: 'copper strands', 1: 'crimp border'}
# --- 台阶伪影缓解(2026-09) ---
REFINE = True          # True = 两段式推理: 全图检测后按 bbox 裁剪 ROI 放大重推理(慢, 但轮廓细约一倍)
REFINE_PAD = 0.25      # ROI 外扩比例(相对 bbox 宽高), 越大重推理时目标占的 proto 格越多
REFINE_MAX_SCALE = 2.0 # ROI 重推理放大倍数上限。小目标(如铜股线)裁剪后会被放大很多,
                       # 超出模型训练时见过的尺度, mask 反而变差、置信度下降; 超限就自动降低重推理 imgsz
SMOOTH_ITERS = 2       # Chaikin 平滑迭代次数, 2 次足够磨圆 4px 台阶; 0 = 不平滑
# --- 诊断开关: 把库内部「process_mask 之后、findContours 之前」的原始 mask 存成黑白图 ---
# 该时点状态(ultralytics 8.4.140): proto 网格(imgsz/4)双线性上采样到 letterbox -> gt(0) 二值化
# -> 按 bbox 裁剪, dtype=uint8、值 0/1。原样保存, 不做任何处理, 存到 OUTPUT_DIR/mask_dump/
DUMP_MASKS = True      # 看完原始 mask 后改回 False
# ============================================================


def smooth_poly(poly, iters=SMOOTH_ITERS):
    """Chaikin 角切割平滑多边形: 把 proto 网格量化产生的 H/V/45° 台阶磨圆。
    台阶振幅约 ±2px(imgsz=1024), 2 次迭代后残余偏差 <1px。
    多边形首尾闭合, np.roll 自动处理最后一笔。"""
    if iters <= 0 or poly is None or len(poly) < 4:
        return poly
    pts = np.asarray(poly, dtype=np.float64)
    for _ in range(iters):
        q = 0.75 * pts + 0.25 * np.roll(pts, -1, axis=0)
        r = 0.25 * pts + 0.75 * np.roll(pts, -1, axis=0)
        pts = np.stack([q, r], axis=1).reshape(-1, 2)
    try:
        import cv2
        # 去掉几乎共线的点(0.3px 容差), 别让导出的 json 太大
        pts = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), 0.3, True).reshape(-1, 2)
    except ImportError:
        pass
    return pts


def dump_raw_mask(mask_tensor, path):
    """诊断: 把 ultralytics 库内部「process_mask 之后、findContours 之前」的原始 mask 存成黑白图。
    8.4.140 里这个时点的状态: proto 网格(imgsz/4)双线性上采样到 letterbox -> gt(0) 二值化
    -> 按 bbox 裁剪, dtype=uint8、值 0/1。原样保存, 不做任何处理(不阈值、不缩放)。"""
    import cv2
    m = mask_tensor.detach().cpu().numpy()
    if m.dtype != np.uint8:
        m = m.astype(np.uint8)
    ok, buf = cv2.imencode('.png', (m * 255).astype(np.uint8))
    if ok:
        buf.tofile(path)


def refine_one(model, orig_img, box, pass1_cls, pass1_conf, conf, imgsz, crops_dir, stem, dump_dir=None):
    """对 pass-1 的一个检测框做 ROI 重推理, 返回 (多边形, cls, conf)。
    失败(ROI 太小/重推理没检出/置信度明显下降)返回 None, 调用方回退用 pass-1 的多边形。"""
    import cv2
    H, W = orig_img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    x0 = max(0.0, x1 - REFINE_PAD * bw)
    y0 = max(0.0, y1 - REFINE_PAD * bh)
    x1c = min(float(W), x2 + REFINE_PAD * bw)
    y1c = min(float(H), y2 + REFINE_PAD * bh)
    if (x1c - x0) < 32 or (y1c - y0) < 32:   # 目标太小, 重推理没有收益
        return None
    crop = orig_img[int(y0):int(y1c), int(x0):int(x1c)]
    # 放大倍数 = 重推理 imgsz / 裁剪尺寸。小目标(如铜股线)会被放大很多,
    # 超出模型训练时见过的尺度后 mask 变差、置信度下降 —— 超限就降低 imgsz。
    imgsz2 = min(imgsz, max(352, 32 * round(REFINE_MAX_SCALE * max(crop.shape[:2]) / 32)))
    crop_path = os.path.join(crops_dir, f'{stem}_{x1:.0f}_{y1:.0f}.jpg')
    ok, buf = cv2.imencode('.jpg', crop)
    if not ok:
        return None
    buf.tofile(crop_path)   # tofile 兼容中文文件名

    r2 = model.predict(source=crop_path, conf=conf, imgsz=imgsz2, verbose=False)[0]
    if r2.masks is None or len(r2.boxes) == 0:
        return None
    # 优先选同类别、且中心离 pass-1 框中心最近的检出
    # (copper strands 在 crimp border 内部, 两个框中心很近, 只按距离选会选错类)
    cx0 = (x1 + x2) / 2 - x0
    cy0 = (y1 + y2) / 2 - y0
    centers = ((r2.boxes.xyxy[:, :2] + r2.boxes.xyxy[:, 2:]) / 2).cpu().numpy()
    d = ((centers - np.array([cx0, cy0])) ** 2).sum(1)
    same = [j for j in range(len(r2.boxes)) if int(r2.boxes.cls[j]) == pass1_cls]
    i = int(min(same, key=lambda j: d[j])) if same else int(d.argmin())
    if dump_dir is not None:
        # ROI 重推理的原始 mask(裁剪图坐标系, letterbox 尺寸), 在访 .xy 前存下
        dump_raw_mask(r2.masks.data[i], os.path.join(
            dump_dir, f'{stem}_roi_c{pass1_cls}_x{int(x0)}_y{int(y0)}.png'))
    if float(r2.boxes.conf[i]) < pass1_conf - 0.05:   # 重推理置信度明显下降, 说明尺度/上下文不合适
        return None
    poly = r2.masks.xy[i].copy()   # 已经是 ROI 原图像素坐标
    if cv2.contourArea(poly.astype(np.float32)) < 100:   # mask 退化成了碎渣
        return None
    poly[:, 0] += x0
    poly[:, 1] += y0
    return poly, int(r2.boxes.cls[i]), float(r2.boxes.conf[i])


def predict_objects(model, input_dir, output_dir, conf, imgsz):
    """两段式推理 + 平滑。返回按图组织的结果列表, 每项:
    {'path', 'orig_img', 'orig_shape', 'objs': [{'poly', 'cls', 'conf'}]}"""
    results = model.predict(source=input_dir, conf=conf, imgsz=imgsz)   # pass-1: 全图检测
    crops_dir = os.path.join(output_dir, '_roi_crops')
    os.makedirs(crops_dir, exist_ok=True)
    dump_dir = os.path.join(output_dir, 'mask_dump') if DUMP_MASKS else None
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
    images = []
    for r in results:
        objs = []
        if r.masks is not None and len(r.masks) > 0:
            stem = os.path.splitext(os.path.basename(r.path))[0]
            for i in range(len(r.boxes)):
                if dump_dir is not None:
                    # findContours 是访问 .xy 时才懒执行的; 在访问前先把库内原始 mask 存下
                    dump_raw_mask(r.masks.data[i], os.path.join(
                        dump_dir, f'{stem}_p1_c{int(r.boxes.cls[i])}_i{i}.png'))
                poly = r.masks.xy[i]                              # pass-1 多边形(回退用)
                cls, cf = int(r.boxes.cls[i]), float(r.boxes.conf[i])
                if REFINE:
                    refined = refine_one(model, r.orig_img, r.boxes.xyxy[i], cls, cf, conf,
                                         imgsz, crops_dir, stem, dump_dir)
                    if refined is not None:
                        poly, cls, cf = refined
                objs.append({'poly': smooth_poly(poly), 'cls': cls, 'conf': cf})
        images.append({'path': r.path, 'orig_img': r.orig_img,
                       'orig_shape': r.orig_shape, 'objs': objs})
    shutil.rmtree(crops_dir, ignore_errors=True)   # 中间裁剪图用完即删
    if dump_dir is not None:
        n_dump = len([f for f in os.listdir(dump_dir) if f.endswith('.png')])
        print(f'· 原始 mask 黑白图 {n_dump} 张已存到 {dump_dir}/ (process_mask 之后、findContours 之前)')
    # 逐图打印各类别最终置信度, 方便检查(比如 strands 重推理后有没有掉)
    for im in images:
        if im['objs']:
            tags = '  '.join(f"{CLASS_NAMES.get(o['cls'], o['cls'])}={o['conf']:.2f}" for o in im['objs'])
            print(f'· {os.path.basename(im["path"])}: {tags}')
    return images


def draw_pred_vis(images, out_vis_dir):
    """把预测多边形画到新图上: 红=copper strands, 绿=crimp border, 带图例+置信度。
    这些线是模型自己标的 —— 用来验证它学得怎么样。"""
    try:
        import cv2
    except ImportError:
        print('· 环境里没有 opencv, 跳过画图(不影响 json 导出)。pip install opencv-python')
        return
    os.makedirs(out_vis_dir, exist_ok=True)
    COLORS = {0: (0, 0, 255), 1: (0, 200, 0)}   # BGR: 0 红, 1 绿(和训练脚本 visual/ 一致)
    saved = 0
    for im in images:
        img = im['orig_img'].copy()
        if img.ndim == 3 and img.shape[2] == 4:   # 万一有 RGBA 图, 转成 BGR
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        for obj in im['objs']:
            pts = np.array(obj['poly'], dtype=np.int32)
            col = COLORS.get(obj['cls'], (255, 255, 255))
            overlay = img.copy()
            cv2.fillPoly(overlay, [pts], col)
            cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)   # 半透明填充
            cv2.polylines(img, [pts], True, col, 2)           # 描边
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(img, f'{CLASS_NAMES.get(obj["cls"], obj["cls"])} {obj["conf"]:.2f}',
                        (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        y0 = 30
        for cid, name in CLASS_NAMES.items():
            cv2.rectangle(img, (10, y0 - 18), (30, y0 - 6), COLORS[cid], -1)
            cv2.putText(img, name, (38, y0 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        COLORS[cid], 2, cv2.LINE_AA)
            y0 += 26
        ok, buf = cv2.imencode('.jpg', img)   # imencode+tofile 兼容中文文件名
        if ok:
            buf.tofile(os.path.join(out_vis_dir, os.path.basename(im['path'])))
            saved += 1
    print(f'· 模型线条已画好 {saved} 张, 存在 {out_vis_dir}/ (红=copper strands, 绿=crimp border)')


def export_labelme(image, out_dir):
    """把一张图的预测结果转成 LabelMe json(多边形点 + 类别 + 图尺寸)"""
    stem = os.path.splitext(os.path.basename(image['path']))[0]
    H, W = image['orig_shape'][:2]
    shapes = []
    for obj in image['objs']:
        pts = [[round(float(x), 1), round(float(y), 1)] for x, y in obj['poly']]
        shapes.append({
            'label': CLASS_NAMES.get(obj['cls'], str(obj['cls'])),
            'points': pts,
            'group_id': None,
            'shape_type': 'polygon',
            'flags': {},
        })
    d = {
        'version': '5.0.1',
        'flags': {},
        'shapes': shapes,
        'imagePath': os.path.basename(image['path']),
        'imageData': None,
        'imageHeight': H,
        'imageWidth': W,
    }
    with open(os.path.join(out_dir, stem + '.json'), 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


def export_yolo_seg(image, out_dir):
    """把一张图的预测结果转成 YOLO-seg txt, 多边形取后处理过的(ROI 重推理 + Chaikin 平滑之后)。
    每行: cls x1 y1 x2 y2 ...(按原图宽高归一化, 6 位小数), 和 train_yolo11_seg.py 的
    convert_json 输出格式一致, 可直接并入训练集 labels/。没检出目标的图不写文件。"""
    if not image['objs']:
        return
    stem = os.path.splitext(os.path.basename(image['path']))[0]
    H, W = image['orig_shape'][:2]
    lines = []
    for obj in image['objs']:
        norm = []
        for x, y in obj['poly']:
            norm += [f'{x / W:.6f}', f'{y / H:.6f}']
        lines.append(f"{obj['cls']} " + ' '.join(norm))
    with open(os.path.join(out_dir, stem + '.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def main(input_dir=None, output_dir=None, conf=None, weights=None):
    # 可选命令行参数: python predict_yolo11_seg.py [输入目录] [输出目录] [置信度]
    # 也可由调用方(如 _ssh_predict.py 的本地 CPU 降级)直接传参, 传 None 时回退到模块常量。
    if input_dir is None:
        input_dir = sys.argv[1] if len(sys.argv) > 1 else INPUT_DIR
    if output_dir is None:
        output_dir = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_DIR
    if conf is None:
        conf = float(sys.argv[3]) if len(sys.argv) > 3 else CONF
    if weights is None:
        weights = WEIGHTS
    from ultralytics import YOLO
    if not os.path.isfile(weights):
        raise SystemExit(f'!! 找不到权重 {weights}\n   先跑 train_yolo11_seg.py 训练完再来。')
    os.makedirs(input_dir, exist_ok=True)
    n_in = len([f for f in os.listdir(input_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    if n_in == 0:
        raise SystemExit(f'!! {input_dir} 里没有图片, 先把图传上去。')
    mode = '两段式(ROI 重推理+平滑)' if REFINE else '单次全图'
    print(f'· 对 {n_in} 张图推理({mode}), 权重: {weights}, 置信度: {conf}')
    model = YOLO(weights)
    images = predict_objects(model, input_dir, output_dir, conf, IMGSZ)
    n_labeled = sum(1 for im in images if im['objs'])
    print(f'· 模型标出了 {n_labeled}/{n_in} 张(没标出的调低置信度再看)')
    draw_pred_vis(images, os.path.join(output_dir, 'pred_vis'))
    if EXPORT_LABELME:
        lm_dir = os.path.join(output_dir, 'labelme')
        os.makedirs(lm_dir, exist_ok=True)
        for im in images:
            export_labelme(im, lm_dir)
        print(f'· LabelMe json 已导出: {lm_dir}/')
        print('  把 json 和对应原图放同一个文件夹, LabelMe 打开微调后并入训练集即可。')
    if EXPORT_YOLO_SEG:
        seg_dir = os.path.join(output_dir, 'labels')
        os.makedirs(seg_dir, exist_ok=True)
        for im in images:
            export_yolo_seg(im, seg_dir)
        n_seg = sum(1 for im in images if im['objs'])
        print(f'· 后处理过的 YOLO-seg labels 已导出 {n_seg} 个 txt: {seg_dir}/ (平滑多边形, 可直接并入训练集)')


if __name__ == '__main__':
    main()

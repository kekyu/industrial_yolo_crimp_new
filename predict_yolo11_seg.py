# -*- coding: utf-8 -*-
"""CrimpVision · 用训练好的 YOLO11-seg 给新图自动标注(预标注)

用途:训练完成后,把没标过的新图扔给模型,它自动画出
     铜导体股线(copper strands)和压接边框(crimp border),
     并导出 LabelMe json —— 你在 LabelMe 里只需检查微调,
     不用从零标。这就是 PRD 里"回流训练"的数据来源。

在 PyCharm 里怎么跑(远程 AutoDL, 和训练同环境):
  一键方式: 直接 Run _ssh_predict.py —— 自动上传本文件、远程运行、
            再把结果下载回本地 C:\\IndustrialYOLO\\pred_download\\ 下(推荐)。
  手动方式:
    1. 把没标过的新图传到 INPUT_DIR(和训练时传数据一样的方法)
    2. Run 本文件
    3. 产物:
       - OUTPUT_DIR/pred_vis/  模型在新图上画出的线条(红=股线, 绿=边框, 带置信度)
       - OUTPUT_DIR/labelme/   LabelMe 格式 json(导入 LabelMe 微调)

想先看模型在验证集的表现(训练时没见过的图),把 INPUT_DIR 改成:
  '/root/autodl-tmp/crimp/yolo_dataset/images/val'
前提:WEIGHTS 指向的 best.pt 已训练出来, 否则会报错。

也可以命令行传参覆盖: python predict_yolo11_seg.py [输入目录] [输出目录] [置信度]
"""
import json
import os
import sys

# ==================== 配置区(只需要改这里)====================
WEIGHTS = '/root/autodl-tmp/crimp/yolo_dataset/runs/crimp_seg_v1/weights/best.pt'
INPUT_DIR  = '/root/autodl-tmp/crimp/new_images'   # 没标过的新图放这里
OUTPUT_DIR = '/root/autodl-tmp/crimp/pred_output'  # 结果都输出到这
CONF  = 0.5     # 置信度阈值: 实测 0.25 每张出 3~9 个重叠假框, 0.5 干净很多; 还是乱就再调高
IMGSZ = 1024    # 和训练保持一致
EXPORT_LABELME = True   # True = 同时导出 LabelMe json, 导入 labelme 人工微调
CLASS_NAMES = {0: 'copper strands', 1: 'crimp border'}
# ============================================================


def draw_pred_vis(results, out_vis_dir):
    """把模型预测的多边形画到新图上: 红=copper strands, 绿=crimp border, 带图例+置信度。
    这些线是模型自己标的 —— 用来验证它学得怎么样。"""
    try:
        import cv2
        import numpy as np
    except ImportError:
        print('· 环境里没有 opencv, 跳过画图(不影响 json 导出)。pip install opencv-python')
        return
    os.makedirs(out_vis_dir, exist_ok=True)
    COLORS = {0: (0, 0, 255), 1: (0, 200, 0)}   # BGR: 0 红, 1 绿(和训练脚本 visual/ 一致)
    saved = 0
    for r in results:
        img = r.orig_img.copy()
        if img.ndim == 3 and img.shape[2] == 4:   # 万一有 RGBA 图, 转成 BGR
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if r.masks is not None:
            for poly, cls, conf in zip(r.masks.xy, r.boxes.cls, r.boxes.conf):
                pts = np.array(poly, dtype=np.int32)
                cid = int(cls)
                col = COLORS.get(cid, (255, 255, 255))
                overlay = img.copy()
                cv2.fillPoly(overlay, [pts], col)
                cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)   # 半透明填充
                cv2.polylines(img, [pts], True, col, 2)           # 描边
                cx, cy = pts.mean(axis=0).astype(int)
                cv2.putText(img, f'{CLASS_NAMES.get(cid, cid)} {float(conf):.2f}',
                            (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        y0 = 30
        for cid, name in CLASS_NAMES.items():
            cv2.rectangle(img, (10, y0 - 18), (30, y0 - 6), COLORS[cid], -1)
            cv2.putText(img, name, (38, y0 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        COLORS[cid], 2, cv2.LINE_AA)
            y0 += 26
        ok, buf = cv2.imencode('.jpg', img)   # imencode+tofile 兼容中文文件名
        if ok:
            buf.tofile(os.path.join(out_vis_dir, os.path.basename(r.path)))
            saved += 1
    print(f'· 模型线条已画好 {saved} 张, 存在 {out_vis_dir}/ (红=copper strands, 绿=crimp border)')


def export_labelme(result, out_dir):
    """把一个推理结果转成 LabelMe json(多边形点 + 类别 + 图尺寸)"""
    stem = os.path.splitext(os.path.basename(result.path))[0]
    H, W = result.orig_shape[:2]
    shapes = []
    if result.masks is not None:
        for poly, cls in zip(result.masks.xy, result.boxes.cls):
            pts = [[round(float(x), 1), round(float(y), 1)] for x, y in poly]
            shapes.append({
                'label': CLASS_NAMES.get(int(cls), str(int(cls))),
                'points': pts,
                'group_id': None,
                'shape_type': 'polygon',
                'flags': {},
            })
    d = {
        'version': '5.0.1',
        'flags': {},
        'shapes': shapes,
        'imagePath': os.path.basename(result.path),
        'imageData': None,
        'imageHeight': H,
        'imageWidth': W,
    }
    with open(os.path.join(out_dir, stem + '.json'), 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


def main():
    # 可选命令行参数: python predict_yolo11_seg.py [输入目录] [输出目录] [置信度]
    input_dir  = sys.argv[1] if len(sys.argv) > 1 else INPUT_DIR
    output_dir = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_DIR
    conf = float(sys.argv[3]) if len(sys.argv) > 3 else CONF
    from ultralytics import YOLO
    if not os.path.isfile(WEIGHTS):
        raise SystemExit(f'!! 找不到权重 {WEIGHTS}\n   先跑 train_yolo11_seg.py 训练完再来。')
    os.makedirs(input_dir, exist_ok=True)
    n_in = len([f for f in os.listdir(input_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    if n_in == 0:
        raise SystemExit(f'!! {input_dir} 里没有图片, 先把图传上去。')
    print(f'· 对 {n_in} 张图推理, 权重: {WEIGHTS}, 置信度: {conf}')
    model = YOLO(WEIGHTS)
    results = model.predict(source=input_dir, conf=conf, imgsz=IMGSZ)
    n_labeled = sum(1 for r in results if r.masks is not None and len(r.masks) > 0)
    print(f'· 模型标出了 {n_labeled}/{n_in} 张(没标出的调低置信度再看)')
    draw_pred_vis(results, os.path.join(output_dir, 'pred_vis'))
    if EXPORT_LABELME:
        lm_dir = os.path.join(output_dir, 'labelme')
        os.makedirs(lm_dir, exist_ok=True)
        for r in results:
            export_labelme(r, lm_dir)
        print(f'· LabelMe json 已导出: {lm_dir}/')
        print('  把 json 和对应原图放同一个文件夹, LabelMe 打开微调后并入训练集即可。')


if __name__ == '__main__':
    main()

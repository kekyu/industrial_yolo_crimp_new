
# -*- coding: utf-8 -*-
"""CrimpVision · 用训练好的 YOLO11-seg 给新图自动标注(预标注)

用途:
    训练完成后, 把没标过的新图扔给模型, 它自动画出
    铜导体股线(copper strands)和压接边框(crimp border),
    并导出 LabelMe json。

2026-09 台阶伪影修复:
    1) REFINE=True:
       全图检测 -> 按 bbox 外扩裁剪 ROI -> ROI 重推理。

    2) SMOOTH_ITERS=2:
       导出的多边形使用 Chaikin 平滑。

2026-10 crop_mask 边界截断修复:
    Ultralytics 的 process_mask() 内部会按照检测 bbox 裁剪 mask。

    A:
        使用 YOLO 原始 bbox
        -> 原始 crop_mask

    B:
        bbox 四周外扩 4%
        每个方向至少外扩 8 个原图像素
        -> 再交给 Ultralytics 原始 process_mask()

    本脚本通过 monkey patch:
        ultralytics.utils.ops.process_mask

    不修改 site-packages 中的 Ultralytics 源码。
"""

import json
import os
import shutil
import sys

import numpy as np
import torch


# ============================================================
# 配置区
# ============================================================

WEIGHTS = (
    '/root/autodl-tmp/crimp/'
    'yolo_dataset/runs/crimp_seg_v1/weights/best.pt'
)

INPUT_DIR = '/root/autodl-tmp/crimp/new_images'

OUTPUT_DIR = '/root/autodl-tmp/crimp/pred_output'

CONF = 0.5

# 和训练保持一致
IMGSZ = 1024

# LabelMe
EXPORT_LABELME = True

# YOLO-seg
EXPORT_YOLO_SEG = True

CLASS_NAMES = {
    0: 'copper strands',
    1: 'crimp border'
}


# ============================================================
# 台阶伪影缓解
# ============================================================

REFINE = True

# ROI 外扩比例
REFINE_PAD = 0.25

# ROI 重推理放大倍数上限
REFINE_MAX_SCALE = 2.0


# ============================================================
# crop_mask 边界截断 A/B 实验
# ============================================================

# True = B 方案
# False = A 原始方案
CROP_PADDING_ENABLED = True

# bbox 每边外扩 4%
CROP_PADDING_RATIO = 0.04

# 每个方向至少外扩 8 个原图像素
CROP_PADDING_MIN = 8


# ============================================================
# 多边形平滑
# ============================================================

SMOOTH_ITERS = 2


# ============================================================
# 原始 mask 诊断
# ============================================================

# True:
#   保存 process_mask 之后、findContours 之前的 mask
#
# 测试完成以后建议改成 False
DUMP_MASKS = True


# ============================================================
# B方案：patch Ultralytics process_mask()
# ============================================================

def install_crop_padding_patch():
    """
    给 Ultralytics process_mask() 增加 bbox padding。

    B方案:
        bbox 四周外扩 4%
        每个方向至少外扩 8 个原图像素

    注意:
        process_mask() 接收到的是模型输入坐标，
        因此需要把“原图像素”换算成模型输入坐标。

    当前项目原始图片:
        1044 × 720
    """

    if not CROP_PADDING_ENABLED:
        print(
            '· crop padding: OFF（A 原始 bbox）'
        )
        return

    from ultralytics.utils import ops

    # --------------------------------------------------------
    # 防止重复 patch
    # --------------------------------------------------------

    if getattr(
        ops.process_mask,
        '_crimp_padding_patch',
        False
    ):
        print(
            f'· crop padding 已启用'
            f' | ratio={CROP_PADDING_RATIO * 100:.1f}%'
            f' | min={CROP_PADDING_MIN}px(原图)'
        )
        return

    # 保存 Ultralytics 原始 process_mask
    original_process_mask = ops.process_mask

    # --------------------------------------------------------
    # 新 process_mask
    # --------------------------------------------------------

    def padded_process_mask(
        protos,
        masks_in,
        bboxes,
        shape,
        upsample=False
    ):

        # 没有 bbox
        if bboxes.numel() == 0:
            return original_process_mask(
                protos,
                masks_in,
                bboxes,
                shape,
                upsample
            )

        # clone，避免修改 Ultralytics 原始 bbox
        bboxes = bboxes.clone()

        # ----------------------------------------------------
        # process_mask 当前使用的模型输入尺寸
        # ----------------------------------------------------

        ih, iw = shape

        # ----------------------------------------------------
        # 原始图片尺寸
        # ----------------------------------------------------

        ORIG_W = 1044.0
        ORIG_H = 720.0

        # ----------------------------------------------------
        # 原图 -> 模型输入的缩放比例
        # ----------------------------------------------------

        gain = min(
            float(iw) / ORIG_W,
            float(ih) / ORIG_H
        )

        # ----------------------------------------------------
        # bbox 宽高
        # ----------------------------------------------------

        bw = bboxes[:, 2] - bboxes[:, 0]
        bh = bboxes[:, 3] - bboxes[:, 1]

        # ----------------------------------------------------
        # 4% 外扩
        # ----------------------------------------------------

        pad_x = (
            bw * CROP_PADDING_RATIO
        )

        pad_y = (
            bh * CROP_PADDING_RATIO
        )

        # ----------------------------------------------------
        # 最少 8 个原图像素
        #
        # 转换到 process_mask 输入坐标
        # ----------------------------------------------------

        min_pad_input = (
            float(CROP_PADDING_MIN) * gain
        )

        pad_x = torch.maximum(
            pad_x,
            torch.full_like(
                pad_x,
                min_pad_input
            )
        )

        pad_y = torch.maximum(
            pad_y,
            torch.full_like(
                pad_y,
                min_pad_input
            )
        )

        # ----------------------------------------------------
        # bbox 四周外扩
        # ----------------------------------------------------

        bboxes[:, 0] -= pad_x
        bboxes[:, 1] -= pad_y

        bboxes[:, 2] += pad_x
        bboxes[:, 3] += pad_y

        # ----------------------------------------------------
        # 防止超出图像
        # ----------------------------------------------------

        bboxes[:, 0].clamp_(0, iw)
        bboxes[:, 1].clamp_(0, ih)

        bboxes[:, 2].clamp_(0, iw)
        bboxes[:, 3].clamp_(0, ih)

        # ----------------------------------------------------
        # 再调用 Ultralytics 原始 process_mask
        # ----------------------------------------------------

        return original_process_mask(
            protos,
            masks_in,
            bboxes,
            shape,
            upsample
        )

    # --------------------------------------------------------
    # 给 patch 函数做标记
    # --------------------------------------------------------

    padded_process_mask._crimp_padding_patch = True

    padded_process_mask._original_process_mask = (
        original_process_mask
    )

    # --------------------------------------------------------
    # 替换 Ultralytics process_mask
    # --------------------------------------------------------

    ops.process_mask = padded_process_mask

    # --------------------------------------------------------
    # 打印实际状态
    # --------------------------------------------------------

    # 当前固定输入:
    # 原图 1044x720
    # 模型输入约 1024x768
    #
    # 用实际输入比例计算日志
    actual_gain = min(
        IMGSZ / 1044.0,
        (IMGSZ * 720.0 / 1044.0) / 720.0
    )

    print(
        f'· crop padding: ON'
        f' | ratio={CROP_PADDING_RATIO * 100:.1f}%'
        f' | min={CROP_PADDING_MIN}px(原图)'
        f' | gain≈{actual_gain:.4f}'
    )


# ============================================================
# 多边形平滑
# ============================================================

def smooth_poly(
    poly,
    iters=SMOOTH_ITERS
):
    """
    Chaikin 角切割平滑多边形。

    作用:
        把 proto 网格量化产生的
        H / V / 45° 台阶磨圆。

    注意:
        这是后处理视觉平滑，
        不改变模型本身。
    """

    if (
        iters <= 0
        or poly is None
        or len(poly) < 4
    ):
        return poly

    pts = np.asarray(
        poly,
        dtype=np.float64
    )

    for _ in range(iters):

        q = (
            0.75 * pts
            + 0.25 * np.roll(
                pts,
                -1,
                axis=0
            )
        )

        r = (
            0.25 * pts
            + 0.75 * np.roll(
                pts,
                -1,
                axis=0
            )
        )

        pts = np.stack(
            [q, r],
            axis=1
        ).reshape(-1, 2)

    try:

        import cv2

        pts = cv2.approxPolyDP(
            pts.astype(np.float32).reshape(
                -1,
                1,
                2
            ),
            0.3,
            True
        ).reshape(-1, 2)

    except ImportError:
        pass

    return pts


# ============================================================
# 保存原始 mask
# ============================================================

def dump_raw_mask(
    mask_tensor,
    path
):
    """
    保存 Ultralytics:

        process_mask()
            ↓
        原始二值 mask
            ↓
        findContours()

    之前的 mask。

    用于诊断 bbox crop 是否截断轮廓。
    """

    import cv2

    m = (
        mask_tensor
        .detach()
        .cpu()
        .numpy()
    )

    if m.dtype != np.uint8:
        m = m.astype(np.uint8)

    ok, buf = cv2.imencode(
        '.png',
        (m * 255).astype(np.uint8)
    )

    if ok:
        buf.tofile(path)


# ============================================================
# ROI 重推理
# ============================================================

def refine_one(
    model,
    orig_img,
    box,
    pass1_cls,
    pass1_conf,
    conf,
    imgsz,
    crops_dir,
    stem,
    dump_dir=None
):
    """
    对 pass-1 的一个检测框做 ROI 重推理。

    返回:
        (多边形, cls, conf)

    如果失败:
        return None

    调用方会自动回退到 pass-1 多边形。
    """

    import cv2

    H, W = orig_img.shape[:2]

    x1, y1, x2, y2 = [
        float(v)
        for v in box
    ]

    bw = x2 - x1
    bh = y2 - y1

    # --------------------------------------------------------
    # ROI 外扩
    # --------------------------------------------------------

    x0 = max(
        0.0,
        x1 - REFINE_PAD * bw
    )

    y0 = max(
        0.0,
        y1 - REFINE_PAD * bh
    )

    x1c = min(
        float(W),
        x2 + REFINE_PAD * bw
    )

    y1c = min(
        float(H),
        y2 + REFINE_PAD * bh
    )

    # ROI 太小
    if (
        (x1c - x0) < 32
        or (y1c - y0) < 32
    ):
        return None

    # --------------------------------------------------------
    # 裁剪 ROI
    # --------------------------------------------------------

    crop = orig_img[
        int(y0):int(y1c),
        int(x0):int(x1c)
    ]

    # --------------------------------------------------------
    # 计算 ROI 重推理尺寸
    # --------------------------------------------------------

    imgsz2 = min(
        imgsz,
        max(
            352,
            32 * round(
                REFINE_MAX_SCALE
                * max(crop.shape[:2])
                / 32
            )
        )
    )

    crop_path = os.path.join(
        crops_dir,
        f'{stem}_{x1:.0f}_{y1:.0f}.jpg'
    )

    ok, buf = cv2.imencode(
        '.jpg',
        crop
    )

    if not ok:
        return None

    buf.tofile(crop_path)

    # --------------------------------------------------------
    # ROI 重推理
    # --------------------------------------------------------

    r2 = model.predict(
        source=crop_path,
        conf=conf,
        imgsz=imgsz2,
        verbose=False
    )[0]

    if (
        r2.masks is None
        or len(r2.boxes) == 0
    ):
        return None

    # --------------------------------------------------------
    # 选择与 pass-1 同类别、中心最近的目标
    # --------------------------------------------------------

    cx0 = (
        (x1 + x2) / 2
        - x0
    )

    cy0 = (
        (y1 + y2) / 2
        - y0
    )

    centers = (
        (
            r2.boxes.xyxy[:, :2]
            + r2.boxes.xyxy[:, 2:]
        )
        / 2
    ).cpu().numpy()

    d = (
        (
            centers
            - np.array(
                [cx0, cy0]
            )
        ) ** 2
    ).sum(1)

    same = [
        j
        for j in range(len(r2.boxes))
        if int(r2.boxes.cls[j])
        == pass1_cls
    ]

    if same:

        i = int(
            min(
                same,
                key=lambda j: d[j]
            )
        )

    else:

        i = int(
            d.argmin()
        )

    # --------------------------------------------------------
    # 保存 ROI mask
    # --------------------------------------------------------

    if dump_dir is not None:

        dump_raw_mask(
            r2.masks.data[i],
            os.path.join(
                dump_dir,
                f'{stem}_roi_c{pass1_cls}'
                f'_x{int(x0)}_y{int(y0)}.png'
            )
        )

    # --------------------------------------------------------
    # 置信度检查
    # --------------------------------------------------------

    if (
        float(r2.boxes.conf[i])
        < pass1_conf - 0.05
    ):
        return None

    # --------------------------------------------------------
    # ROI mask 多边形
    # --------------------------------------------------------

    poly = r2.masks.xy[i].copy()

    # --------------------------------------------------------
    # 防止退化 mask
    # --------------------------------------------------------

    if (
        cv2.contourArea(
            poly.astype(np.float32)
        )
        < 100
    ):
        return None

    # --------------------------------------------------------
    # ROI 坐标 -> 原图坐标
    # --------------------------------------------------------

    poly[:, 0] += x0
    poly[:, 1] += y0

    return (
        poly,
        int(r2.boxes.cls[i]),
        float(r2.boxes.conf[i])
    )


# ============================================================
# 主推理函数
# ============================================================

def predict_objects(
    model,
    input_dir,
    output_dir,
    conf,
    imgsz
):
    """
    两段式推理 + 平滑。

    返回:

    [
        {
            'path': ...,
            'orig_img': ...,
            'orig_shape': ...,
            'objs': [
                {
                    'poly': ...,
                    'cls': ...,
                    'conf': ...
                }
            ]
        }
    ]
    """

    # ========================================================
    # Pass-1 全图检测
    #
    # 注意:
    # 此时 process_mask 已经被 patch。
    # ========================================================

    results = model.predict(
        source=input_dir,
        conf=conf,
        imgsz=imgsz
    )

    # ========================================================
    # ROI 临时目录
    # ========================================================

    crops_dir = os.path.join(
        output_dir,
        '_roi_crops'
    )

    os.makedirs(
        crops_dir,
        exist_ok=True
    )

    # ========================================================
    # mask dump
    # ========================================================

    dump_dir = (
        os.path.join(
            output_dir,
            'mask_dump'
        )
        if DUMP_MASKS
        else None
    )

    if dump_dir:
        os.makedirs(
            dump_dir,
            exist_ok=True
        )

    images = []

    # ========================================================
    # 遍历图片
    # ========================================================

    for r in results:

        objs = []

        if (
            r.masks is not None
            and len(r.masks) > 0
        ):

            stem = os.path.splitext(
                os.path.basename(r.path)
            )[0]

            # ------------------------------------------------
            # 遍历检测目标
            # ------------------------------------------------

            for i in range(
                len(r.boxes)
            ):

                cls = int(
                    r.boxes.cls[i]
                )

                cf = float(
                    r.boxes.conf[i]
                )

                # ------------------------------------------------
                # 保存 Pass-1 原始 mask
                #
                # .xy 尚未访问前保存
                # ------------------------------------------------

                if dump_dir is not None:

                    dump_raw_mask(
                        r.masks.data[i],
                        os.path.join(
                            dump_dir,
                            f'{stem}_p1_c{cls}_i{i}.png'
                        )
                    )

                # ------------------------------------------------
                # Pass-1 多边形
                # ------------------------------------------------

                poly = r.masks.xy[i]

                # ------------------------------------------------
                # Pass-2 ROI refine
                # ------------------------------------------------

                if REFINE:

                    refined = refine_one(
                        model,
                        r.orig_img,
                        r.boxes.xyxy[i],
                        cls,
                        cf,
                        conf,
                        imgsz,
                        crops_dir,
                        stem,
                        dump_dir
                    )

                    if refined is not None:

                        poly, cls, cf = refined

                # ------------------------------------------------
                # 最终平滑
                # ------------------------------------------------

                poly = smooth_poly(
                    poly
                )

                objs.append({
                    'poly': poly,
                    'cls': cls,
                    'conf': cf
                })

        # ----------------------------------------------------
        # 保存当前图片结果
        # ----------------------------------------------------

        images.append({
            'path': r.path,
            'orig_img': r.orig_img,
            'orig_shape': r.orig_shape,
            'objs': objs
        })

    # ========================================================
    # 删除 ROI 临时图片
    # ========================================================

    shutil.rmtree(
        crops_dir,
        ignore_errors=True
    )

    # ========================================================
    # mask dump 统计
    # ========================================================

    if dump_dir is not None:

        n_dump = len([
            f
            for f in os.listdir(
                dump_dir
            )
            if f.endswith('.png')
        ])

        print(
            f'· 原始 mask 黑白图 '
            f'{n_dump} 张已存到 '
            f'{dump_dir}/ '
            f'(process_mask 之后、'
            f'findContours 之前)'
        )

    # ========================================================
    # 打印最终置信度
    # ========================================================

    for im in images:

        if im['objs']:

            tags = '  '.join(
                f"{CLASS_NAMES.get(o['cls'], o['cls'])}"
                f"={o['conf']:.2f}"
                for o in im['objs']
            )

            print(
                f'· '
                f'{os.path.basename(im["path"])}'
                f': {tags}'
            )

    return images


# ============================================================
# 可视化
# ============================================================

def draw_pred_vis(
    images,
    out_vis_dir
):
    """
    把预测多边形画到图片上。

    0 = copper strands
    1 = crimp border
    """

    try:
        import cv2

    except ImportError:

        print(
            '· 环境里没有 opencv, '
            '跳过画图'
        )

        return

    os.makedirs(
        out_vis_dir,
        exist_ok=True
    )

    COLORS = {
        0: (0, 0, 255),
        1: (0, 200, 0)
    }

    saved = 0

    for im in images:

        img = im[
            'orig_img'
        ].copy()

        # RGBA -> BGR
        if (
            img.ndim == 3
            and img.shape[2] == 4
        ):

            img = cv2.cvtColor(
                img,
                cv2.COLOR_BGRA2BGR
            )

        # ----------------------------------------------------
        # 画每个目标
        # ----------------------------------------------------

        for obj in im['objs']:

            pts = np.array(
                obj['poly'],
                dtype=np.int32
            )

            col = COLORS.get(
                obj['cls'],
                (255, 255, 255)
            )

            overlay = img.copy()

            cv2.fillPoly(
                overlay,
                [pts],
                col
            )

            cv2.addWeighted(
                overlay,
                0.4,
                img,
                0.6,
                0,
                img
            )

            cv2.polylines(
                img,
                [pts],
                True,
                col,
                2
            )

            cx, cy = (
                pts.mean(axis=0)
                .astype(int)
            )

            cv2.putText(
                img,
                f'{CLASS_NAMES.get(obj["cls"], obj["cls"])} '
                f'{obj["conf"]:.2f}',
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                col,
                2,
                cv2.LINE_AA
            )

        # ----------------------------------------------------
        # 图例
        # ----------------------------------------------------

        y0 = 30

        for cid, name in CLASS_NAMES.items():

            cv2.rectangle(
                img,
                (10, y0 - 18),
                (30, y0 - 6),
                COLORS[cid],
                -1
            )

            cv2.putText(
                img,
                name,
                (38, y0 - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                COLORS[cid],
                2,
                cv2.LINE_AA
            )

            y0 += 26

        # ----------------------------------------------------
        # 保存
        # ----------------------------------------------------

        ok, buf = cv2.imencode(
            '.jpg',
            img
        )

        if ok:

            buf.tofile(
                os.path.join(
                    out_vis_dir,
                    os.path.basename(
                        im['path']
                    )
                )
            )

            saved += 1

    print(
        f'· 模型线条已画好 '
        f'{saved} 张, '
        f'存在 {out_vis_dir}/ '
        f'(红=copper strands, '
        f'绿=crimp border)'
    )


# ============================================================
# LabelMe 导出
# ============================================================

def export_labelme(
    image,
    out_dir
):
    """
    一张图片 -> LabelMe JSON
    """

    stem = os.path.splitext(
        os.path.basename(
            image['path']
        )
    )[0]

    H, W = image[
        'orig_shape'
    ][:2]

    shapes = []

    for obj in image['objs']:

        pts = [
            [
                round(float(x), 1),
                round(float(y), 1)
            ]
            for x, y in obj['poly']
        ]

        shapes.append({
            'label': CLASS_NAMES.get(
                obj['cls'],
                str(obj['cls'])
            ),
            'points': pts,
            'group_id': None,
            'shape_type': 'polygon',
            'flags': {}
        })

    d = {
        'version': '5.0.1',
        'flags': {},
        'shapes': shapes,
        'imagePath': os.path.basename(
            image['path']
        ),
        'imageData': None,
        'imageHeight': H,
        'imageWidth': W
    }

    with open(
        os.path.join(
            out_dir,
            stem + '.json'
        ),
        'w',
        encoding='utf-8'
    ) as f:

        json.dump(
            d,
            f,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# YOLO-seg 导出
# ============================================================

def export_yolo_seg(
    image,
    out_dir
):
    """
    一张图片 -> YOLO-seg txt

    使用最终多边形:
        ROI refine
        +
        Chaikin smooth
    """

    if not image['objs']:
        return

    stem = os.path.splitext(
        os.path.basename(
            image['path']
        )
    )[0]

    H, W = image[
        'orig_shape'
    ][:2]

    lines = []

    for obj in image['objs']:

        norm = []

        for x, y in obj['poly']:

            norm += [
                f'{x / W:.6f}',
                f'{y / H:.6f}'
            ]

        lines.append(
            f"{obj['cls']} "
            + ' '.join(norm)
        )

    with open(
        os.path.join(
            out_dir,
            stem + '.txt'
        ),
        'w',
        encoding='utf-8'
    ) as f:

        f.write(
            '\n'.join(lines)
            + '\n'
        )


# ============================================================
# main
# ============================================================

def main(
    input_dir=None,
    output_dir=None,
    conf=None,
    weights=None
):
    """
    主程序。

    命令行:
        python predict_yolo11_seg.py
        python predict_yolo11_seg.py 输入目录 输出目录 置信度
    """

    # --------------------------------------------------------
    # 命令行参数
    # --------------------------------------------------------

    if input_dir is None:

        input_dir = (
            sys.argv[1]
            if len(sys.argv) > 1
            else INPUT_DIR
        )

    if output_dir is None:

        output_dir = (
            sys.argv[2]
            if len(sys.argv) > 2
            else OUTPUT_DIR
        )

    if conf is None:

        conf = (
            float(sys.argv[3])
            if len(sys.argv) > 3
            else CONF
        )

    if weights is None:
        weights = WEIGHTS

    # --------------------------------------------------------
    # 导入 YOLO
    # --------------------------------------------------------

    from ultralytics import YOLO

    # --------------------------------------------------------
    # 检查权重
    # --------------------------------------------------------

    if not os.path.isfile(weights):

        raise SystemExit(
            f'!! 找不到权重 {weights}\n'
            f'   先跑 train_yolo11_seg.py '
            f'训练完再来。'
        )

    # --------------------------------------------------------
    # 创建输入目录
    # --------------------------------------------------------

    os.makedirs(
        input_dir,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 统计图片
    # --------------------------------------------------------

    n_in = len([
        f
        for f in os.listdir(input_dir)
        if f.lower().endswith(
            (
                '.jpg',
                '.jpeg',
                '.png',
                '.bmp'
            )
        )
    ])

    if n_in == 0:

        raise SystemExit(
            f'!! {input_dir} 里没有图片, '
            f'先把图传上去。'
        )

    # --------------------------------------------------------
    # 模式
    # --------------------------------------------------------

    mode = (
        '两段式(ROI 重推理+平滑)'
        if REFINE
        else '单次全图'
    )

    print(
        f'· 对 {n_in} 张图推理'
        f'({mode}), '
        f'权重: {weights}, '
        f'置信度: {conf}'
    )

    # --------------------------------------------------------
    # 加载模型
    # --------------------------------------------------------

    model = YOLO(
        weights
    )

    # --------------------------------------------------------
    # ★★★ 关键 ★★★
    #
    # 必须在第一次 model.predict() 之前
    # 安装 crop padding patch
    # --------------------------------------------------------

    install_crop_padding_patch()

    # --------------------------------------------------------
    # 正式预测
    # --------------------------------------------------------

    images = predict_objects(
        model,
        input_dir,
        output_dir,
        conf,
        IMGSZ
    )

    # --------------------------------------------------------
    # 统计检测结果
    # --------------------------------------------------------

    n_labeled = sum(
        1
        for im in images
        if im['objs']
    )

    print(
        f'· 模型标出了 '
        f'{n_labeled}/{n_in} 张'
        f'(没标出的调低置信度再看)'
    )

    # --------------------------------------------------------
    # 可视化
    # --------------------------------------------------------

    draw_pred_vis(
        images,
        os.path.join(
            output_dir,
            'pred_vis'
        )
    )

    # --------------------------------------------------------
    # LabelMe
    # --------------------------------------------------------

    if EXPORT_LABELME:

        lm_dir = os.path.join(
            output_dir,
            'labelme'
        )

        os.makedirs(
            lm_dir,
            exist_ok=True
        )

        for im in images:

            export_labelme(
                im,
                lm_dir
            )

        print(
            f'· LabelMe json 已导出: '
            f'{lm_dir}/'
        )

        print(
            '  把 json 和对应原图放同一个文件夹, '
            'LabelMe 打开微调后并入训练集即可。'
        )

    # --------------------------------------------------------
    # YOLO-seg
    # --------------------------------------------------------

    if EXPORT_YOLO_SEG:

        seg_dir = os.path.join(
            output_dir,
            'labels'
        )

        os.makedirs(
            seg_dir,
            exist_ok=True
        )

        for im in images:

            export_yolo_seg(
                im,
                seg_dir
            )

        n_seg = sum(
            1
            for im in images
            if im['objs']
        )

        print(
            f'· 后处理过的 YOLO-seg labels '
            f'已导出 {n_seg} 个 txt: '
            f'{seg_dir}/ '
            f'(平滑多边形, 可直接并入训练集)'
        )


# ============================================================
# 程序入口
# ============================================================

if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""CrimpVision · YOLO11-seg 双掩膜训练脚本(copper strands / crimp border)

功能:LabelMe JSON → YOLO-seg 格式 → 自动找原图 → 分层划分 train/val
     → 生成 data.yaml → 训练 YOLO11m-seg(PRD W2 里程碑:双掩膜模型首版)

在 PyCharm 里怎么跑(远程已连 AutoDL):
  1. 先把数据传到 AutoDL(任选一种):
     a) PyCharm: Tools → Deployment → 配置 SFTP 后右键文件夹 Upload
     b) 命令行 scp(在本地终端执行, 换成你自己的 AutoDL 机器地址):
        scp -r "C:/Users/Leona keke/Desktop/images(1)/label" root@你的AutoDL:/root/autodl-tmp/crimp/
        scp -r "C:/Users/Leona keke/Desktop/wuqi数据标注" root@你的AutoDL:/root/autodl-tmp/crimp/images
  2. PyCharm 解释器选 AutoDL 的远程 Python(已配好), 直接 Run 本文件。
     (远程解释器模式下 PyCharm 会自动把本文件同步到远程再执行)
  3. 首次运行会自动下载 yolo11m-seg.pt 预训练权重, 之后开始训练。

也可以先在本机 ONLY_PREPARE=True 跑一遍, 只转换+划分不训练, 检查数据集有没有问题。
"""
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict

# ==================== 配置区(只需要改这里)====================
# --- 数据位置:本机(Windows) ---
# JSON_DIR = r'C:\Users\Leona keke\Desktop\images(1)\label'   # LabelMe json 文件夹(34 个)
# IMG_DIR  = r'C:\Users\Leona keke\Desktop\wuqi数据标注'        # 原图文件夹(34 张)

# --- 数据位置:AutoDL 远程 ---
# 尽量改成你实际的路径;记不清/路径里多了一层 crimp 也没关系——
# 下面两个路径不存在时, 脚本会在 SEARCH_ROOT 里自动搜索定位, 并打印找到的真实路径。
JSON_DIR = '/root/autodl-tmp/crimp/my_data/labels'   # LabelMe json 文件夹(34 个)
IMG_DIR  = '/root/autodl-tmp/crimp/my_data/images'   # 原图文件夹(34 张)
SEARCH_ROOT = '/root/autodl-tmp'   # 自动搜索根目录(上面两个路径找不到时用)

OUT_ROOT = '/root/autodl-tmp/crimp/yolo_dataset'  # 生成的数据集 + 训练产物都放这里

MODEL      = 'yolo11m-seg.pt'  # 按 PRD 用 m;想先冒烟跑得快可换 'yolo11s-seg.pt'
EPOCHS     = 200               # 34 张小数据集, early stopping 会自动提前停
IMGSZ      = 1280              # 原图 1027x770, 不用缩太多;细节多, 分辨率别低于 640
BATCH      = 8                 # 32GB 显存很稳;想更快可试 16
DEVICE     = 0                 # AutoDL 单卡就是 0
TRAIN_RATIO = 0.8              # 27 张训练 / 7 张验证(先训练一部分就靠这个)
SEED       = 42
RESUME     = False             # 断点续训:改成 True(project/name 要和上次一致)
RUN_NAME   = 'crimp_seg_v1'
ONLY_PREPARE = False           # True = 只转换+划分+检查, 不训练(建议先跑一次)
MAKE_VISUAL = True             # True = 把标注多边形用不同颜色画到图上, 存到 visual/ 供检查

# 类别映射: 标注名(小写)-> 类别编号。含历史拼写兼容。
CLASS_MAP = {
    'copper strands': 0,   # 铜导体股线
    'cooper strands': 0,   # 旧标注拼写(兼容)
    'crimp border': 1,     # 压接边框
    'copper border': 1,    # 疑似笔误, 自动并入 crimp border
}
# ============================================================


def log(msg):
    print(f'· {msg}')


def step0_env_check():
    """环境自检:torch / CUDA / ultralytics"""
    import torch
    log(f'Python {sys.version.split()[0]} | PyTorch {torch.__version__}')
    if torch.cuda.is_available():
        log(f'CUDA 可用: {torch.cuda.get_device_name(0)} (显存 {torch.cuda.get_device_properties(0).total_memory/1024**3:.0f} GB)')
    else:
        if not ONLY_PREPARE:
            sys.exit('!! 没有检测到 CUDA。请确认 PyCharm 解释器选的是 AutoDL 远程 Python,而不是本机。')
        log('没有 CUDA(本机), 但 ONLY_PREPARE=True, 只做数据准备, 继续。')
    try:
        import ultralytics
        log(f'ultralytics {ultralytics.__version__}')
    except ImportError:
        sys.exit('!! 远程环境没装 ultralytics。在 PyCharm 终端执行: pip install ultralytics')


def build_img_index(img_dir):
    """递归建立 文件名主干 -> 图片路径 的索引(兼容图片放在子文件夹)"""
    idx = defaultdict(list)
    for root, _, files in os.walk(img_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                idx[os.path.splitext(f)[0]].append(os.path.join(root, f))
    return idx


def resolve_data_paths():
    """定位标注/原图目录: 优先用配置的 JSON_DIR/IMG_DIR;
    不存在则从 SEARCH_ROOT 往下自动搜索:
      标注目录 = json 文件最多的目录;
      原图目录 = 与 json 同名图片匹配最多、且目录内无关图片最少的目录。
    返回 (json_dir, img_dir), 找不到返回 (None, None)。"""
    if os.path.isdir(JSON_DIR) and os.path.isdir(IMG_DIR):
        return JSON_DIR, IMG_DIR
    log(f'配置的路径不完整, 在 {SEARCH_ROOT} 下自动搜索(路径里多一层 crimp 也能找到)...')
    json_dirs = Counter()
    img_index = defaultdict(list)
    out_abs = os.path.abspath(OUT_ROOT)
    SKIP_DIRS = {'node_modules', '.git', '__pycache__', '.idea', '.vscode',
                 'site-packages', 'dist-packages', '.venv', 'venv', '.cache'}
    for root, dirs, files in os.walk(SEARCH_ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if os.path.abspath(root).startswith(out_abs):
            dirs[:] = []        # 跳过脚本自己生成的数据集目录, 防止重复运行时搜到它
            continue
        for f in files:
            full = os.path.join(root, f)
            if f.endswith('.json'):
                json_dirs[root] += 1
            elif f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                img_index[os.path.splitext(f)[0]].append(full)
    if not json_dirs:
        return None, None
    json_dir = json_dirs.most_common(1)[0][0]
    top5 = ', '.join(f'{os.path.basename(d)}={n}' for d, n in json_dirs.most_common(5))
    log(f'  候选标注目录(前5): {top5} -> 选 json 最多的')
    stems = {os.path.splitext(f)[0] for f in os.listdir(json_dir) if f.endswith('.json')}
    dir_hits = Counter()
    dir_imgs = Counter()
    for stem, paths in img_index.items():
        for p in paths:
            d = os.path.dirname(p)
            dir_imgs[d] += 1
            if stem in stems:
                dir_hits[d] += 1
    if dir_hits:
        # 命中数优先; 命中相同时, 目录里"无关图片"越少越好(避免搜到 base/ 这类老库)
        img_dir = max(dir_hits, key=lambda d: (dir_hits[d], -dir_imgs[d]))
    else:   # 原图可能就和 json 放在同一个文件夹(LabelMe 默认如此)
        same = [f for f in os.listdir(json_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        img_dir = json_dir if same else None
    return json_dir, img_dir


def draw_labels_vis(records, out_vis_dir):
    """把每个标注多边形画到原图上做可视化检查:
    铜导体股线(copper strands)=红色, 压接边框(crimp border)=绿色, 左上角带图例。
    注意: 这些只是给人看的检查图, 训练用的还是没画过的原图。"""
    try:
        import cv2
        import numpy as np
    except ImportError:
        log('  环境里没有 opencv, 跳过可视化(不影响训练)。可 pip install opencv-python')
        return
    os.makedirs(out_vis_dir, exist_ok=True)
    COLORS = {0: (0, 0, 255), 1: (0, 200, 0)}          # BGR: 0 红, 1 绿
    NAMES = {0: 'copper strands', 1: 'crimp border'}
    saved = 0
    for r in records:
        # 用 fromfile+imdecode 读图: cv2.imread 在 Windows 上读不了中文路径
        img = cv2.imdecode(np.fromfile(r['img'], dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            log(f'  读不了图片: {r["img"]}')
            continue
        H, W = img.shape[:2]
        for ln in r['lines']:
            parts = ln.split()
            cid = int(parts[0])
            pts = np.array([[float(parts[i]) * W, float(parts[i + 1]) * H]
                            for i in range(1, len(parts), 2)], dtype=np.int32)
            overlay = img.copy()
            cv2.fillPoly(overlay, [pts], COLORS.get(cid, (255, 255, 255)))
            cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)   # 半透明填充
            cv2.polylines(img, [pts], True, COLORS.get(cid, (255, 255, 255)), 2)
        y0 = 30
        for cid, name in NAMES.items():
            cv2.rectangle(img, (10, y0 - 18), (30, y0 - 6), COLORS[cid], -1)
            cv2.putText(img, name, (38, y0 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        COLORS[cid], 2, cv2.LINE_AA)
            y0 += 26
        ok, buf = cv2.imencode('.jpg', img)   # imencode+tofile 同理兼容中文路径
        if ok:
            buf.tofile(os.path.join(out_vis_dir, r['stem'] + '.jpg'))
            saved += 1
    log(f'可视化完成: {saved} 张已画好标注, 存在 {out_vis_dir}/ (红=copper strands, 绿=crimp border)')


def convert_json(json_path):
    """单个 LabelMe json -> YOLO-seg 行列表 + 该图包含的类别集合"""
    with open(json_path, encoding='utf-8') as f:
        d = json.load(f)
    W, H = d['imageWidth'], d['imageHeight']
    lines, classes = [], set()
    for s in d['shapes']:
        label = s['label'].strip().lower()
        cid = CLASS_MAP.get(label)
        if cid is None:
            log(f'  跳过未知类别 {s["label"]!r} <- {os.path.basename(json_path)}')
            continue
        pts = s['points']
        if s['shape_type'] == 'rectangle':   # 矩形标注转四点
            (x1, y1), (x2, y2) = pts[0], pts[1]
            pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        norm = []
        for x, y in pts:
            norm += [f'{x / W:.6f}', f'{y / H:.6f}']
        lines.append(f'{cid} ' + ' '.join(norm))
        classes.add(cid)
    return lines, classes


def prepare_dataset():
    """转换 + 找图 + 划分, 返回 (yaml 路径, 统计信息)"""
    json_dir, img_dir = resolve_data_paths()
    if json_dir is None or img_dir is None:
        sys.exit(f'!! 找不到标注或原图。请改 JSON_DIR/IMG_DIR, 或确认数据已传到 {SEARCH_ROOT} 下面。')
    log(f'使用标注目录: {json_dir}')
    log(f'使用原图目录: {img_dir}')

    jsons = sorted(f for f in os.listdir(json_dir) if f.endswith('.json'))
    if not jsons:
        sys.exit(f'!! {json_dir} 里没有 json 文件。')
    log(f'找到 {len(jsons)} 个 LabelMe json, 开始转换...')

    img_idx = build_img_index(img_dir)
    if img_dir != json_dir:   # 原图也可能和 json 放在同一个文件夹(LabelMe 默认如此)
        for k, v in build_img_index(json_dir).items():
            img_idx.setdefault(k, []).extend(v)
    records = []
    cls_counter = Counter()
    for j in jsons:
        json_path = os.path.join(json_dir, j)
        lines, classes = convert_json(json_path)
        if not lines:
            log(f'  警告: {j} 没有有效标注, 已排除(不能用于训练)')
            continue
        stem = os.path.splitext(j)[0]
        cands = img_idx.get(stem)
        if not cands:
            log(f'  警告: {j} 在原图目录里找不到同名图片, 已排除')
            continue
        if len(cands) > 1:
            log(f'  提示: {j} 匹配到多张同名图, 取第一张 {os.path.basename(cands[0])}')
        records.append({'stem': stem, 'lines': lines, 'classes': classes, 'img': cands[0]})
        for ln in lines:
            cls_counter[int(ln.split()[0])] += 1   # 按形状数统计, 不是按图片数
    log(f'转换完成: {len(records)}/{len(jsons)} 张可用')
    log(f'类别形状数: 铜导体股线(copper strands)={cls_counter[0]}, 压接边框(crimp border)={cls_counter[1]}')

    if MAKE_VISUAL:
        draw_labels_vis(records, os.path.join(OUT_ROOT, 'visual'))

    # ---- 分层划分: 保证每种"类别组合"的图在 train/val 里都有, 小数据集不落空 ----
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for r in records:
        groups[tuple(sorted(r['classes']))].append(r)
    train, val = [], []
    for key, items in groups.items():
        items = items[:]
        rng.shuffle(items)
        n_val = max(1, round(len(items) * (1 - TRAIN_RATIO))) if len(items) >= 2 else 0
        if n_val >= len(items):
            n_val = len(items) - 1
        train += items[:-n_val] if n_val else items
        val += items[-n_val:] if n_val else []
    log(f'划分结果: train={len(train)} 张 / val={len(val)} 张 (比例 {TRAIN_RATIO})')

    if not all(c in set().union(*(r['classes'] for r in train)) for c in (0, 1)):
        sys.exit('!! 训练集里缺少某个类别, 检查标注。')

    # ---- 落盘(先清空旧文件: 防止数据增删后旧图残留在 train/val 里污染训练) ----
    for sub in ('images', 'labels'):
        for split in ('train', 'val'):
            p = os.path.join(OUT_ROOT, sub, split)
            if os.path.isdir(p):
                shutil.rmtree(p)
            os.makedirs(p, exist_ok=True)
    for split, recs in (('train', train), ('val', val)):
        for r in recs:
            shutil.copy(r['img'], os.path.join(OUT_ROOT, 'images', split, os.path.basename(r['img'])))
            with open(os.path.join(OUT_ROOT, 'labels', split, r['stem'] + '.txt'), 'w', encoding='utf-8') as f:
                f.write('\n'.join(r['lines']) + '\n')

    yaml_path = os.path.join(OUT_ROOT, 'data.yaml')
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(f'# 自动生成, 勿手改\n'
                f'path: {OUT_ROOT}\n'
                f'train: images/train\n'
                f'val: images/val\n'
                f'names:\n'
                f'  0: copper strands\n'
                f'  1: crimp border\n')
    log(f'数据集就绪: {OUT_ROOT}')
    log(f'  images/train {len(train)} 张, labels/train {len(train)} 个 txt')
    log(f'  images/val   {len(val)} 张, labels/val   {len(val)} 个 txt')

    if ' ' in OUT_ROOT and not ONLY_PREPARE:
        log('!! 警告: OUT_ROOT 路径含空格, ultralytics 可能读不了 data.yaml。'
            'Windows 本机训练请把路径换成无空格目录;AutoDL 的 /root/... 路径没问题。')
    return yaml_path, len(train), len(val)


def train(yaml_path):
    """训练"""
    from ultralytics import YOLO
    log(f'加载模型 {MODEL}(首次运行会联网下载预训练权重)...')
    model = YOLO(MODEL)
    log(f'开始训练: epochs={EPOCHS}, imgsz={IMGSZ}, batch={BATCH}, device={DEVICE}, 保存名={RUN_NAME}')
    model.train(
        data=yaml_path,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        project=os.path.join(OUT_ROOT, 'runs'),
        name=RUN_NAME,
        seed=SEED,
        resume=RESUME,
        patience=30,        # 30 个 epoch 没涨就提前停, 小数据集防止白烧时间
        close_mosaic=10,    # 最后 10 个 epoch 关掉 mosaic, 让模型适应真实分辨率
        save_period=10,     # 每 10 个 epoch 存一次
        plots=True,
        val=True,
        exist_ok=True,
    )
    best = os.path.join(OUT_ROOT, 'runs', RUN_NAME, 'weights', 'best.pt')
    log(f'训练完成! 最佳权重: {best}')
    log('下一步(导出 CPU 推理用 ONNX, 对齐 PRD 无 GPU 约束):')
    log(f'  from ultralytics import YOLO')
    log(f'  YOLO(r"{best}").export(format="onnx", imgsz={IMGSZ}, simplify=True)')


if __name__ == '__main__':
    step0_env_check()
    yaml_path, n_train, n_val = prepare_dataset()
    if ONLY_PREPARE:
        log('ONLY_PREPARE=True, 数据准备完成, 不训练。确认无误后把它改成 False 再跑。')
        sys.exit(0)
    train(yaml_path)

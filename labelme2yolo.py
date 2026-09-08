# -*- coding: utf-8 -*-
"""LabelMe JSON -> YOLO11 分割格式 (yolo11-seg)

用法:
    python labelme2yolo.py --input 你的json文件夹 --output 输出txt文件夹
    python labelme2yolo.py --input strand2/labels2 --output yolo_seg/labels --copy-images strand2/images

注意: 类别名和编号在下面 CLASSES 里改, 要和 data.yaml 里的 names 一致。
"""
import json, os, argparse, shutil

# 类别映射: 标注时用的名字 -> 类别编号(0,1,2...)
CLASSES = {
    'terminal': 0,        # 端子区域
    'strand': 1,          # 铜丝/导体
    'cooper strands': 1,  # 兼容旧标注名
}


def convert(json_path, out_dir):
    with open(json_path, encoding='utf-8') as f:
        d = json.load(f)
    W, H = d['imageWidth'], d['imageHeight']
    lines = []
    for s in d['shapes']:
        label = s['label'].strip().lower()
        if label not in CLASSES:
            print(f'[跳过] 未知类别 {s["label"]!r} <- {os.path.basename(json_path)}')
            continue
        pts = s['points']
        if s['shape_type'] == 'rectangle':
            x1, y1 = pts[0]; x2, y2 = pts[1]
            pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        norm = []
        for x, y in pts:
            norm += [f'{x / W:.6f}', f'{y / H:.6f}']
        lines.append(f"{CLASSES[label]} " + ' '.join(norm))
    if not lines:
        print(f'[警告] 无有效标注: {os.path.basename(json_path)}')
        return False
    base = os.path.splitext(os.path.basename(json_path))[0]
    with open(os.path.join(out_dir, base + '.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='LabelMe JSON -> YOLO seg txt')
    ap.add_argument('--input', required=True, help='LabelMe json 文件夹')
    ap.add_argument('--output', required=True, help='输出的 txt 文件夹')
    ap.add_argument('--copy-images', default='', help='(可选)原图文件夹, 自动把对应图片拷到输出目录')
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    jsons = [f for f in os.listdir(args.input) if f.endswith('.json')]
    ok = 0
    for j in jsons:
        if convert(os.path.join(args.input, j), args.output):
            ok += 1
            if args.copy_images:
                img = None
                for ext in ('.jpg', '.jpeg', '.png', '.bmp'):
                    cand = os.path.join(args.copy_images, os.path.splitext(j)[0] + ext)
                    if os.path.exists(cand):
                        img = cand
                        break
                if img:
                    shutil.copy(img, os.path.join(args.output, os.path.basename(img)))
                else:
                    print(f'[警告] 找不到 {j} 对应的图片')
    print(f'完成: {ok}/{len(jsons)} 个 JSON 已转换')

# -*- coding: utf-8 -*-
"""脱敏演示数据生成：样本图片/标注统一重命名为匿名编号（sample-01、sample-02…）。

用途：参赛视频录制用的演示数据。只读 --src，绝不动原始数据；结果写到 --dst：
  - 图片/标注按纯编号命名（sample-01.jpg），不带公/母/全包等原始命名残段，
    文件内容与标注文本里出现的料号、旧文件名也一并替换为匿名编号
  - 对照表 _mapping.csv 写到输出目录（默认在桌面、仓库之外，不进 git）

料号识别（仅用于对照表溯源）：文件名开头的「主型号.编码」，兼容点/空格/误字分隔：
    9.99.000001.公2 2# B.jpg     -> 9.99.000001
    9.99   000002 母1   #4.jpg    -> 9.99.000002
    9.99  在000003 自动机母1 6#  -> 9.99.000003
    （以上为示意格式，非真实料号）

用法：
    .venv\\Scripts\\python.exe anonymize_samples.py
    .venv\\Scripts\\python.exe anonymize_samples.py --src D:\\data\\real --dst D:\\data\\demo
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp'}
JSON_SUFFIX = '.json'
# 主型号(如 1.29/1.30) + 分隔(点/空格/误输入的"在") + 4~7 位编码
PART_RE = re.compile(r'^\s*(\d+\.\d+)[.\s]*?在?\s*(\d{4,7})')


def part_of(stem):
    """文件名主干 → 规范料号（主型号.编码），仅写进对照表；识别不出返回 None。"""
    m = PART_RE.match(stem)
    return '%s.%s' % (m.group(1), m.group(2)) if m else None


def main():
    ap = argparse.ArgumentParser(description='样本脱敏：料号 -> sample-NN')
    ap.add_argument('--src', default=r'C:\Users\Leona keke\Desktop\testpic',
                    help='真实样本目录（只读，不会被修改）')
    ap.add_argument('--dst', default=r'C:\Users\Leona keke\Desktop\testpic_anonymized',
                    help='脱敏输出目录（对照表也写在这里）')
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    if not src.is_dir():
        sys.exit('源目录不存在: %s' % src)
    if src.resolve() == dst.resolve() or dst.resolve() in src.resolve().parents:
        sys.exit('输出目录不能就是源目录（会污染原始数据）')

    files = sorted(p for p in src.iterdir()
                   if p.suffix.lower() in IMAGE_SUFFIXES | {JSON_SUFFIX})
    if not files:
        sys.exit('源目录里没有图片/标注文件: %s' % src)

    # 纯编号命名：每个文件一个 sample-NN，不携带原命名的任何残段。
    # 料号只进对照表用于溯源，不再出现在输出文件名里。
    dst.mkdir(parents=True, exist_ok=True)
    # 清掉上次跑出来的旧文件，避免新旧两套命名混在一起
    for old in dst.iterdir():
        if old.suffix.lower() in IMAGE_SUFFIXES | {JSON_SUFFIX, '.csv'}:
            old.unlink()

    rows = []
    stem_map = {}   # 旧文件名主干 -> 新编号（给标注 JSON 替换 imagePath 用）
    part_sid = {}   # 规范料号 -> 该料号首个文件的新编号（给 JSON 文本替换用）
    for i, p in enumerate(files):
        sid = 'sample-%02d' % (i + 1)
        stem_map[p.stem] = sid
        part = part_of(p.stem) or ''
        if part and part not in part_sid:
            part_sid[part] = sid
        rows.append([sid, part, p.name, sid + p.suffix.lower(), str(p)])

    def desensitize(text):
        # 先整名替换（覆盖 imagePath 里的旧文件名），再替换文本里单独出现的料号
        for old, new in sorted(stem_map.items(), key=lambda kv: -len(kv[0])):
            text = text.replace(old, new)
        for part, sid in sorted(part_sid.items(), key=lambda kv: -len(kv[0])):
            text = text.replace(part, sid)
        return text

    for p, row in zip(files, rows):
        out = dst / row[3]
        if p.suffix.lower() == JSON_SUFFIX:
            out.write_text(desensitize(p.read_text(encoding='utf-8')),
                           encoding='utf-8')
        else:
            shutil.copy2(p, out)

    skipped = [p.name for p in files if part_of(p.stem) is None]
    mapping = dst / '_mapping.csv'   # 对照表跟数据放一起，默认在仓库之外
    with mapping.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['sample_id', 'part_no', 'original_file', 'new_file',
                    'original_path'])
        w.writerows(rows)

    print('文件 %d 个已脱敏输出到 %s' % (len(rows), dst))
    for sid, part, old, new, _ in rows:
        print('  %-10s %-14s %s' % (sid, part or '(未识别)', old))
    if skipped:
        print('注意: %d 个文件名识别不出料号，对照表 part_no 为空: %s'
              % (len(skipped), skipped))
    print('对照表: %s （本地留存，勿提交仓库）' % mapping)


if __name__ == '__main__':
    main()

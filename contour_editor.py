# -*- coding: utf-8 -*-
"""CrimpVision · 预测 labels 轮廓编辑器(最普通版, 无缩放)

用途:打开 predict_yolo11_seg.py 预测产出的 LabelMe json(labelme/ 目录),
     在图上拖动/增删多边形顶点人工修正, 保存时:
       - 回写 LabelMe json(首次覆盖前自动备份 xxx.json.bak)
       - 重新生成 YOLO-seg txt(归一化 6 位小数, 写到 json 目录旁的 labels/ 子目录,
         可直接并入训练集 labels/ 回流训练)

启动方式:
  双击 contour_editor.bat(推荐)
  或 python contour_editor.py [图片文件夹] [json文件夹]
  不传参数会弹两个文件夹选择框, 并记住上次选择(.contour_editor_dirs.json)。
  图片文件夹会递归查找(原图分散在多个子文件夹时, 直接选上级目录即可)。

交互:
  按住顶点拖动 = 移动该点(实时更新)
  或: 点中顶点松开 -> 顶点被抓住(黄色高亮)跟着鼠标走 -> 点空白处(或 Esc)放下
  双击边上     = 在边上插入一个新点
  右键顶点     = 删除该点(每个多边形最少保留 3 个点)
  快捷键: ←/→ 上/下一张, Ctrl+S 保存, Ctrl+Z 撤销, Esc 放下顶点, 滚轮滚动图片

自检: python contour_editor.py --selftest   (不弹窗, 只测保存/导出函数)
"""
import copy
import json
import math
import os
import shutil
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

# ==================== 配置区 ====================
VERTEX_TOL = 9        # 鼠标命中顶点的像素容差
EDGE_TOL = 6          # 鼠标命中边的像素容差
MIN_PTS = 3           # 每个多边形最少保留的点数
UNDO_DEPTH = 50       # 撤销栈深度
COLORS = {'copper strands': '#e53935', 'crimp border': '#43a047'}  # 和 pred_vis 配色一致
FALLBACK_COLOR = '#fb8c00'
NAME2CLS = {'copper strands': 0, 'crimp border': 1}   # 类别名 -> YOLO 类别号
LAST_DIRS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.contour_editor_dirs.json')
# ================================================


# ==================== 纯函数(文件读写, 可自检) ====================

def pair_files(img_dir, json_dir):
    """按 imagePath 文件名把 json 和原图配对(图片文件夹递归查找, 可以指到上级目录)。
    返回 (pairs, missing): pairs = [(json路径, 图片路径), ...], missing = [没找到原图的 json 名]"""
    index = {}
    for root, dirs, files in os.walk(img_dir):
        dirs[:] = [d for d in dirs if not d.startswith('$')]
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                index.setdefault(f.lower(), os.path.join(root, f))   # 重名取第一个
    pairs, missing = [], []
    for f in sorted(os.listdir(json_dir)):
        if not f.lower().endswith('.json'):
            continue
        jp = os.path.join(json_dir, f)
        img = None
        try:
            name = os.path.basename(load_json(jp).get('imagePath', ''))
        except Exception:
            name = ''
        if name:
            img = index.get(name.lower())
        if not img:   # imagePath 缺失/不对时退回到 stem 匹配
            stem = os.path.splitext(f)[0].lower()
            for ext in ('.jpg', '.jpeg', '.png', '.bmp'):
                img = index.get(stem + ext)
                if img:
                    break
        if img:
            pairs.append((jp, img))
        else:
            missing.append(f)
    return pairs, missing


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save_json(path, data):
    """回写 json, 首次覆盖前备份 path + '.bak'"""
    bak = path + '.bak'
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def shapes_to_yolo_lines(shapes, W, H):
    """shapes -> YOLO-seg txt 行列表(和 predict_yolo11_seg.py export_yolo_seg 格式一致:
    每行 cls x1 y1 x2 y2 ... 按原图宽高归一化 6 位小数)。未知类别跳过。"""
    lines = []
    for sh in shapes:
        cls = NAME2CLS.get(sh['label'])
        if cls is None:
            print(f"· 跳过未知类别 '{sh['label']}', 不写入 txt")
            continue
        norm = []
        for x, y in sh['points']:
            norm += [f'{x / W:.6f}', f'{y / H:.6f}']
        lines.append(f"{cls} " + ' '.join(norm))
    return lines


def txt_path_for(json_dir, stem):
    """txt 写到 json 目录旁的 labels/ 子目录(对齐 pred_download/new/labels 布局)"""
    return os.path.join(os.path.dirname(json_dir) or '.', 'labels', stem + '.txt')


def dist_point_seg(px, py, a, b):
    """点 (px,py) 到线段 ab 的距离"""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


# ==================== 界面 ====================

class ContourEditor:
    def __init__(self, root, img_dir, json_dir):
        self.root = root
        self.img_dir = img_dir
        self.json_dir = json_dir
        self.pairs, self.missing = pair_files(img_dir, json_dir)
        self.idx = 0
        self.data = None        # 当前 json dict
        self.image = None       # PIL 图
        self.photo = None       # ImageTk 引用(防被回收)
        self.shapes_pts = []    # 编辑中的点 [[[x,y],...], ...] 浮点
        self.dirty = False
        self.undo_stack = []
        self.drag = None        # [shape_i, vertex_i] 按住拖动中
        self.drag_moved = False
        self.grab = None        # (shape_i, vertex_i) 抓住模式: 点中松开后跟着鼠标走

        root.title('轮廓编辑器 · 预测 labels 人工修正')
        root.geometry('1400x850')
        style = ttk.Style()
        style.configure('.', font=('微软雅黑', 10))

        main = ttk.Frame(root, padding=4)
        main.pack(fill='both', expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        # ---- 左边: 画布 + 滚动条(无缩放, 图大就用滚动条) ----
        cw_frame = ttk.Frame(main)
        cw_frame.grid(row=0, column=0, sticky='nsew')
        cw_frame.rowconfigure(0, weight=1)
        cw_frame.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(cw_frame, bg='#2e2e2e', highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky='nsew')
        vsb = ttk.Scrollbar(cw_frame, orient='vertical', command=self.canvas.yview)
        vsb.grid(row=0, column=1, sticky='ns')
        hsb = ttk.Scrollbar(cw_frame, orient='horizontal', command=self.canvas.xview)
        hsb.grid(row=1, column=0, sticky='ew')
        self.canvas.configure(xscrollcommand=hsb.set, yscrollcommand=vsb.set)

        self.canvas.bind('<Button-1>', self.on_press)
        self.canvas.bind('<B1-Motion>', self.on_drag)
        self.canvas.bind('<ButtonRelease-1>', self.on_release)
        self.canvas.bind('<Double-Button-1>', self.on_double)
        self.canvas.bind('<Button-3>', self.on_right)
        self.canvas.bind('<Motion>', self.on_motion)
        self.canvas.bind('<MouseWheel>', self.on_wheel)

        # ---- 右边: 面板 ----
        side = ttk.Frame(main, padding=8)
        side.grid(row=0, column=1, sticky='ns')
        self.info_var = tk.StringVar(value='-')
        ttk.Label(side, textvariable=self.info_var, wraplength=230).pack(anchor='w')
        ttk.Separator(side).pack(fill='x', pady=6)

        btns = ttk.Frame(side)
        btns.pack(fill='x')
        ttk.Button(btns, text='← 上一张', width=8, command=self.prev).grid(row=0, column=0, padx=2)
        ttk.Button(btns, text='下一张 →', width=8, command=self.next_).grid(row=0, column=1, padx=2)
        ttk.Button(btns, text='保存 (Ctrl+S)', command=self.save).grid(row=1, column=0, padx=2, pady=4, sticky='ew')
        ttk.Button(btns, text='撤销 (Ctrl+Z)', command=self.undo).grid(row=1, column=1, padx=2, pady=4, sticky='ew')
        ttk.Separator(side).pack(fill='x', pady=6)

        self.status_var = tk.StringVar(value='已保存')
        self.status_label = ttk.Label(side, textvariable=self.status_var)
        self.status_label.pack(anchor='w')
        ttk.Separator(side).pack(fill='x', pady=6)

        self.legend_frame = ttk.Frame(side)
        self.legend_frame.pack(anchor='w', fill='x')
        self.legend_vars = []
        for name, color in COLORS.items():
            row = ttk.Frame(self.legend_frame)
            row.pack(anchor='w', pady=1, fill='x')
            tk.Label(row, bg=color, width=2).pack(side='left', padx=(0, 4))
            v = tk.StringVar(value=name)
            ttk.Label(row, textvariable=v).pack(side='left')
            self.legend_vars.append(v)

        ttk.Separator(side).pack(fill='x', pady=6)
        tips = ('←/→ 上/下一张    滚轮滚动\n'
                '按住顶点拖动 = 移动\n'
                '或: 点中顶点松开, 跟着鼠标走,\n'
                '再点空白处放下(黄色=已抓住)\n'
                '双击边上 = 插入新点\n'
                '右键顶点 = 删除该点\n'
                'Esc = 放下顶点')
        ttk.Label(side, text=tips, foreground='#666666', justify='left').pack(anchor='w')

        # 快捷键
        root.bind('<Control-s>', lambda e: self.save())
        root.bind('<Control-z>', lambda e: self.undo())
        root.bind('<Left>', lambda e: self.prev())
        root.bind('<Right>', lambda e: self.next_())
        root.bind('<Escape>', lambda e: self.drop_grab())
        root.protocol('WM_DELETE_WINDOW', self.on_close)

        self.load_current()

    # ---- 加载/切换 ----
    def load_current(self):
        jp, ip = self.pairs[self.idx]
        self.data = load_json(jp)
        self.image = Image.open(ip).convert('RGB')
        self.photo = ImageTk.PhotoImage(self.image)
        self.shapes_pts = [[[float(x), float(y)] for x, y in sh['points']]
                           for sh in self.data['shapes']]
        self.undo_stack.clear()
        self.dirty = False
        self.drag = None
        self.grab = None
        self.canvas.delete('all')
        self.canvas.create_image(0, 0, anchor='nw', image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, self.image.width, self.image.height))
        self.redraw()
        self.update_info()

    def update_info(self):
        jp, _ = self.pairs[self.idx]
        self.info_var.set(f"{self.idx + 1}/{len(self.pairs)}  {os.path.basename(jp)}")
        self.root.title(f'轮廓编辑器 ({len(self.pairs)} 张配对) · {os.path.basename(jp)}')
        self.update_status()

    def goto(self, new_idx):
        if self.dirty and not self.confirm_save():
            return
        self.idx = new_idx % len(self.pairs)
        self.load_current()

    def prev(self):
        if self.pairs:
            self.goto(self.idx - 1)

    def next_(self):
        if self.pairs:
            self.goto(self.idx + 1)

    def on_wheel(self, e):
        self.canvas.yview_scroll(-1 * (e.delta // 120), 'units')

    # ---- 画图 ----
    def redraw(self):
        self.canvas.delete('shape')
        active = tuple(self.drag) if self.drag else self.grab
        for si, pts in enumerate(self.shapes_pts):
            color = COLORS.get(self.data['shapes'][si]['label'], FALLBACK_COLOR)
            flat = [c for p in pts for c in p]
            if len(pts) >= 3:
                self.canvas.create_polygon(*flat, fill=color, stipple='gray50',
                                           outline=color, width=2, tags='shape')
            else:
                self.canvas.create_line(*flat, flat[0], flat[1], fill=color, width=2, tags='shape')
            for vi, (x, y) in enumerate(pts):
                if active == (si, vi):   # 拖拽中/抓住的顶点放大高亮, 一眼看到抓住的是哪个
                    self.canvas.create_rectangle(x - 5, y - 5, x + 5, y + 5,
                                                 fill='#ffeb3b', outline='#f57f17', width=2, tags='shape')
                else:
                    self.canvas.create_rectangle(x - 4, y - 4, x + 4, y + 4,
                                                 fill='white', outline=color, width=1.5, tags='shape')
        # 图例: 类别名 + 点数
        for (name, _), v in zip(COLORS.items(), self.legend_vars):
            n = 0
            if self.data:
                for si, sh in enumerate(self.data['shapes']):
                    if sh['label'] == name:
                        n = len(self.shapes_pts[si])
            v.set(f"{name}  ({n} 点)")

    def update_status(self):
        if self.dirty:
            self.status_var.set('● 已修改, 未保存')
            self.status_label.configure(foreground='#c62828')
        else:
            self.status_var.set('已保存')
            self.status_label.configure(foreground='#2e7d32')

    # ---- 命中检测 ----
    def find_vertex(self, x, y):
        best, bestd = None, VERTEX_TOL
        for si, pts in enumerate(self.shapes_pts):
            for vi, (px, py) in enumerate(pts):
                d = math.hypot(px - x, py - y)
                if d < bestd:
                    best, bestd = (si, vi), d
        return best

    def find_edge(self, x, y):
        """返回 (si, i): 命中 shape si 的第 i->i+1 条边, 插入位置 i+1"""
        best, bestd = None, EDGE_TOL
        for si, pts in enumerate(self.shapes_pts):
            n = len(pts)
            if n < 2:
                continue
            for i in range(n):
                d = dist_point_seg(x, y, pts[i], pts[(i + 1) % n])
                if d < bestd:
                    best, bestd = (si, i), d
        return best

    # ---- 编辑事件 ----
    def undo_snapshot(self):
        if self.undo_stack and self.undo_stack[-1] == self.shapes_pts:
            return   # 和上次快照没变化就不重复压栈
        self.undo_stack.append(copy.deepcopy(self.shapes_pts))
        if len(self.undo_stack) > UNDO_DEPTH:
            self.undo_stack.pop(0)

    def set_dirty(self):
        if not self.dirty:
            self.dirty = True
            self.update_status()

    def on_press(self, e):
        v = self.find_vertex(e.x, e.y)
        if v:
            self.grab = None   # 按住了新顶点, 旧的抓住状态作废
            self.drag = list(v)
            self.drag_moved = False
            self.undo_snapshot()
        else:
            self.drag = None
            if self.grab:
                self.grab = None   # 点空白处 = 放下
                self.redraw()

    def on_drag(self, e):
        if not self.drag:
            return
        self.drag_moved = True
        si, vi = self.drag
        self.shapes_pts[si][vi] = [float(e.x), float(e.y)]
        self.set_dirty()
        self.redraw()

    def on_release(self, e):
        if self.drag and not self.drag_moved:
            # 点中顶点没拖动就松开 -> 进入抓住模式: 顶点跟着鼠标走, 点空白处放下
            self.grab = tuple(self.drag)
            self.flash('已抓住顶点: 移动鼠标拖动, 点空白处(或 Esc)放下')
            self.redraw()
        self.drag = None
        self.drag_moved = False

    def on_motion(self, e):
        if self.drag:
            return   # B1 拖动交给 on_drag
        if self.grab:
            si, vi = self.grab
            self.shapes_pts[si][vi] = [float(e.x), float(e.y)]
            self.set_dirty()
            self.redraw()
            return
        # 悬停反馈: 鼠标到顶点上变成十字移动光标
        self.canvas.configure(cursor='fleur' if self.find_vertex(e.x, e.y) else '')

    def drop_grab(self):
        if self.grab:
            self.grab = None
            self.redraw()

    def on_double(self, e):
        edge = self.find_edge(e.x, e.y)
        if edge and not self.drag and not self.find_vertex(e.x, e.y):
            # 双击点离已有顶点太近时不插(避免叠出零长边)
            si, i = edge
            self.grab = None
            self.undo_snapshot()
            self.shapes_pts[si].insert(i + 1, [float(e.x), float(e.y)])
            self.set_dirty()
            self.redraw()
        self.drag = None

    def on_right(self, e):
        self.grab = None
        v = self.find_vertex(e.x, e.y)
        if not v:
            return
        si, vi = v
        if len(self.shapes_pts[si]) <= MIN_PTS:
            self.flash(f'最少保留 {MIN_PTS} 个点, 不能再删')
            return
        self.undo_snapshot()
        del self.shapes_pts[si][vi]
        self.set_dirty()
        self.redraw()

    def undo(self):
        self.grab = None
        if self.undo_stack:
            self.shapes_pts = self.undo_stack.pop()
            self.redraw()

    def flash(self, msg):
        old = self.status_var.get()
        self.status_var.set(msg)
        self.status_label.configure(foreground='#c62828')
        self.root.after(1500, lambda: (self.status_var.set(old), self.update_status()))

    # ---- 保存 ----
    def save(self):
        if not self.data:
            return False
        # 1) 回写 LabelMe json(和 predict 导出一样保留 1 位小数)
        for sh, pts in zip(self.data['shapes'], self.shapes_pts):
            sh['points'] = [[round(x, 1), round(y, 1)] for x, y in pts]
        jp, _ = self.pairs[self.idx]
        save_json(jp, self.data)
        # 2) 重新生成 YOLO-seg txt
        W, H = self.image.size
        lines = shapes_to_yolo_lines(self.data['shapes'], W, H)
        stem = os.path.splitext(os.path.basename(jp))[0]
        tp = txt_path_for(self.json_dir, stem)
        if lines:
            os.makedirs(os.path.dirname(tp), exist_ok=True)
            with open(tp, 'w', encoding='utf-8') as f:
                f.write('\n'.join(lines) + '\n')
        elif os.path.exists(tp):
            os.remove(tp)   # 多边形全删光了就删掉 txt(和 predict 行为一致)
        self.dirty = False
        self.update_status()
        self.flash('已保存 → ' + os.path.basename(jp))
        return True

    # ---- 退出/切换前的确认 ----
    def confirm_save(self):
        r = messagebox.askyesnocancel('未保存', '当前图片有未保存的修改, 要保存吗?')
        if r is None:
            return False          # 取消
        if r:
            return self.save()
        return True               # 不保存直接走

    def on_close(self):
        if self.dirty and not self.confirm_save():
            return
        self.root.destroy()


# ==================== 自检(不弹窗) ====================

def selftest():
    import tempfile
    tmp = tempfile.mkdtemp()
    jp = os.path.join(tmp, 't.json')
    data = {
        'version': '5.0.1', 'flags': {},
        'shapes': [
            {'label': 'copper strands', 'points': [[10.0, 10.0], [90.0, 10.0], [90.0, 90.0]],
             'group_id': None, 'shape_type': 'polygon', 'flags': {}},
            {'label': 'crimp border', 'points': [[0.0, 0.0], [200.0, 0.0], [200.0, 100.0], [0.0, 100.0]],
             'group_id': None, 'shape_type': 'polygon', 'flags': {}},
        ],
        'imagePath': 't.jpg', 'imageData': None, 'imageHeight': 100, 'imageWidth': 200,
    }
    json.dump(data, open(jp, 'w', encoding='utf-8'))
    save_json(jp, data)
    assert os.path.exists(jp + '.bak'), '.bak 备份没生成'
    lines = shapes_to_yolo_lines(data['shapes'], 200, 100)
    assert lines == [
        '0 0.050000 0.100000 0.450000 0.100000 0.450000 0.900000',
        '1 0.000000 0.000000 1.000000 0.000000 1.000000 1.000000 0.000000 1.000000',
    ], lines
    back = load_json(jp)
    assert back['shapes'][0]['points'] == data['shapes'][0]['points'], 'json 读回不一致'
    assert dist_point_seg(0, 0, (0, 10), (10, 10)) == 10.0
    print('selftest OK(保存备份 / json 读回 / txt 归一化导出 / 点到线段距离)')


# ==================== 启动 ====================

def pick_dirs():
    last = {}
    if os.path.exists(LAST_DIRS_FILE):
        try:
            last = json.load(open(LAST_DIRS_FILE, encoding='utf-8'))
        except Exception:
            pass
    img_dir = filedialog.askdirectory(title='① 选图片文件夹(原图, 可指到上级目录, 会往下找)',
                                      initialdir=last.get('img_dir', os.path.expanduser('~')))
    if not img_dir:
        return None, None
    json_dir = filedialog.askdirectory(title='② 选 labelme json 文件夹(预测结果)',
                                       initialdir=last.get('json_dir', img_dir))
    if not json_dir:
        return None, None
    try:
        json.dump({'img_dir': img_dir, 'json_dir': json_dir},
                  open(LAST_DIRS_FILE, 'w', encoding='utf-8'), ensure_ascii=False)
    except Exception:
        pass
    return img_dir, json_dir


def main():
    if '--selftest' in sys.argv:
        selftest()
        return
    if len(sys.argv) >= 3:
        img_dir, json_dir = sys.argv[1], sys.argv[2]
    else:
        img_dir, json_dir = pick_dirs()
    if not img_dir or not json_dir:
        print('未选择文件夹, 退出。')
        return
    pairs, missing = pair_files(img_dir, json_dir)
    if not pairs:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror('没有配对', '图片文件夹和 json 文件夹里没有同名文件, 检查一下:\n'
                            f'图片: {img_dir}\njson:  {json_dir}')
        root.destroy()
        return
    if missing:
        root = tk.Tk()
        root.withdraw()
        head = '\n'.join(missing[:10]) + ('\n...' if len(missing) > 10 else '')
        messagebox.showwarning('部分 json 没找到原图', f'{len(missing)} 张 json 没配到原图, 已跳过:\n{head}')
        root.destroy()
    root = tk.Tk()
    ContourEditor(root, img_dir, json_dir)
    root.mainloop()


if __name__ == '__main__':
    main()

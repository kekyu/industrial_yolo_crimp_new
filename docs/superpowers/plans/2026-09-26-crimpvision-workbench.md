# CrimpVision 质检工作台(A1+A5)实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 做一个本地运行的质检工作台网页:上传一张压接截面原图 → 一键自动检测(本地 ONNX 推理)+ 测量 → 图上画内外轮廓与测量线 → 右侧面板显示 Ch/Cw/αw(+La)→ 导出 CSV。

**Architecture:** Vue 3 + Vite + Element Plus 单页前端,FastAPI 薄封装后端。后端启动时加载一次 `models/best.onnx`(ultralytics,ONNX Runtime CPU 后端)常驻内存;`/api/analyze` 一条龙完成 推理 → `measure_full.measure_all` → `measure_run.draw_one` 画线 → PNG base64 返回。前端构建产物 dist 由 FastAPI 托管,`run_workbench.bat` 一条命令演示。

**Tech Stack:** Python 3.12(.venv)、FastAPI + uvicorn + python-multipart、ultralytics 8.4.160(本地已有)、Vue 3 + Vite + Element Plus(Node v24 已装)

**Spec:** `docs/superpowers/specs/2026-09-26-crimpvision-workbench-design.md`

## Global Constraints

- 运行环境:`C:\IndustrialYOLO\.venv\Scripts\python.exe`;命令都在 `C:\IndustrialYOLO` 目录下执行
- 新增 Python 依赖仅三个:fastapi、uvicorn、python-multipart(multipart 上传必需);前端依赖仅 vue、element-plus、vite、@vitejs/plugin-vue
- 权重固定 `C:\IndustrialYOLO\models\best.onnx`;置信度固定 0.5;不做 REFINE 两段式;imgsz 默认 640、可选 1024
- 复用 `crimp_measure/measure_full.py` 的 `measure_all` 和根目录 `measure_run.py` 的 `draw_one`;**禁止 import `_ssh_predict.py`**(批处理桥,与工作台无关)
- 测量单位:面板显示 px/deg(unit 由后端 measure_all 返回,前端原样显示);`pass` 字段恒 null;αw/La 无法计算时 value 为 null,不报错
- 状态语义:`ok` / `partial`(无内轮廓,Ch/Cw 有值 αw/La 为 null)/ `no_detection` / `geometry_error`(带 error 字段,用 GeometryError.status 原文)
- CSV 由**前端**生成:列 `sample,ch_px,cw_px,aw_deg,la_px,status`,UTF-8 带 BOM(`\ufeff`),文件名 `<样本名>_measure.csv`
- 端口 8765;后端 500 响应不泄露堆栈;临时文件用完即删,不落盘到项目目录
- 前端界面全中文;Element Plus 全量引入(单页应用,包体积无所谓)
- 提交信息不加 Co-Authored-By 行

---

## 文件结构

| 文件 | 职责 |
|---|---|
| `workbench/__init__.py`(新建) | 空文件,让 `workbench.backend.app` 可被 uvicorn 以包路径导入 |
| `workbench/backend/__init__.py`(新建) | 同上 |
| `workbench/backend/engine.py`(新建) | 单图管线:推理 → 选轮廓 → measure_all → draw_one 画线 → 组装结果 dict。不加载模型(模型由 app.py 注入) |
| `workbench/backend/app.py`(新建) | FastAPI:lifespan 加载模型、/api/health、/api/analyze、托管 frontend/dist |
| `workbench/backend/tests/conftest.py`(新建) | 让 pytest 里 `import engine` / `import app` 可解析 |
| `workbench/backend/tests/fakes.py`(新建) | FakeModel/FakeResult 推理替身,只实现 engine 用到的属性 |
| `workbench/backend/tests/test_engine.py`(新建) | engine 单测(Task 1/2 分两次写入) |
| `workbench/backend/tests/test_api.py`(新建) | API 错误路径 + 假模型全链路测试 |
| `workbench/frontend/package.json`(新建) | npm 依赖与脚本 |
| `workbench/frontend/vite.config.js`(新建) | dev 代理 /api → 8765 |
| `workbench/frontend/index.html`(新建) | 挂载点 |
| `workbench/frontend/src/main.js`(新建) | 引入 Element Plus 并挂载 |
| `workbench/frontend/src/App.vue`(新建) | 唯一页面:上传、结果图、数据面板、CSV 导出 |
| `workbench/run_workbench.bat`(新建) | 演示启动:检查权重与 dist → uvicorn → 开浏览器 |

---

### Task 1: 工作台骨架 + engine 推理与轮廓选择

**Files:**
- Create: `workbench/__init__.py`、`workbench/backend/__init__.py`(空文件)
- Create: `workbench/backend/engine.py`(本任务只含 `run_detection` 与 `pick_contours`,`analyze_file` 在 Task 2)
- Test: `workbench/backend/tests/conftest.py`、`workbench/backend/tests/fakes.py`、`workbench/backend/tests/test_engine.py`

**Interfaces:**
- Consumes: 无(第一个任务)
- Produces(后续任务依赖,签名以本任务为准):
  - `engine.run_detection(model, img_bytes, imgsz, conf=engine.CONF) -> list[{'poly': np.ndarray(N,2), 'cls': int, 'conf': float}]`
  - `engine.pick_contours(objs) -> (outer: np.ndarray|None, inner: np.ndarray|None)`
  - `engine.CLASS_NAMES = {0: 'copper strands', 1: 'crimp border'}`、`engine.CONF = 0.5`
  - `tests/fakes.py` 的 `FakeModel`、`FakeResult`(Task 3 复用)

- [ ] **Step 1: 建目录骨架**

```bash
mkdir -p /c/IndustrialYOLO/workbench/backend/tests /c/IndustrialYOLO/workbench/frontend
touch /c/IndustrialYOLO/workbench/__init__.py /c/IndustrialYOLO/workbench/backend/__init__.py
```

- [ ] **Step 2: 写测试基建 conftest.py 与 fakes.py**

`workbench/backend/tests/conftest.py`:

```python
# -*- coding: utf-8 -*-
import sys
from pathlib import Path

# pytest 里既能 `import engine/app`, 又让 app.py 里的 `from workbench.backend import engine` 可解析
PROJECT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'workbench' / 'backend'))
```

`workbench/backend/tests/fakes.py`:

```python
# -*- coding: utf-8 -*-
"""推理结果的轻量替身: 只实现 engine.run_detection 用到的属性。"""
import numpy as np


class FakeBoxes:
    def __init__(self, cls, conf):
        self.cls = np.asarray(cls)
        self.conf = np.asarray(conf)

    def __len__(self):
        return len(self.cls)


class FakeMasks:
    def __init__(self, polys):
        self.xy = [np.asarray(p, dtype=float) for p in polys]


class FakeResult:
    def __init__(self, polys, cls, conf):
        self.masks = FakeMasks(polys) if polys else None
        self.boxes = FakeBoxes(cls, conf)


class FakeModel:
    """predict(source=..., conf=..., imgsz=...) -> [FakeResult]"""
    def __init__(self, result=None):
        self.result = result if result is not None else FakeResult([], [], [])

    def predict(self, source=None, conf=None, imgsz=None):
        return [self.result]
```

- [ ] **Step 3: 写失败的测试**

`workbench/backend/tests/test_engine.py`:

```python
# -*- coding: utf-8 -*-
import numpy as np

import engine
from fakes import FakeModel, FakeResult


def rect_points(w, h, dx=0, dy=0):
    """合成矩形轮廓(逆时针 4 点, 可平移)。"""
    return np.array([[dx, dy], [dx + w, dy], [dx + w, dy + h], [dx, dy + h]], dtype=float)


def make_jpg_bytes(size=(200, 120)):
    from io import BytesIO
    from PIL import Image
    buf = BytesIO()
    Image.new('RGB', size, (40, 40, 40)).save(buf, format='JPEG')
    return buf.getvalue()


def test_run_detection_returns_objs():
    outer = rect_points(100, 40, 10, 10)
    inner = rect_points(50, 20, 35, 20)
    model = FakeModel(FakeResult([outer, inner], [1, 0], [0.9, 0.8]))
    objs = engine.run_detection(model, make_jpg_bytes(), imgsz=640)
    assert len(objs) == 2
    assert objs[0]['cls'] == 1 and objs[1]['cls'] == 0


def test_run_detection_no_masks():
    model = FakeModel(FakeResult([], [], []))
    assert engine.run_detection(model, make_jpg_bytes(), imgsz=640) == []


def test_pick_contours_picks_largest_per_class():
    big = rect_points(100, 40)
    small = rect_points(30, 10, 5, 5)     # 同类别的小框应被丢弃
    inner = rect_points(50, 20, 20, 10)
    objs = [{'poly': big, 'cls': 1, 'conf': 0.9},
            {'poly': small, 'cls': 1, 'conf': 0.8},
            {'poly': inner, 'cls': 0, 'conf': 0.7}]
    outer, inn = engine.pick_contours(objs)
    assert outer is big and inn is inner


def test_pick_contours_drops_degenerate_polys():
    objs = [{'poly': np.array([[0, 0], [1, 1]]), 'cls': 1, 'conf': 0.9}]
    outer, inner = engine.pick_contours(objs)
    assert outer is None and inner is None
```

- [ ] **Step 4: 运行测试验证失败**

Run: `cd /c/IndustrialYOLO && .venv/Scripts/python.exe -m pytest workbench/backend/tests/test_engine.py -v`
Expected: FAIL,`ModuleNotFoundError: No module named 'engine'`

- [ ] **Step 5: 写 engine.py(Task 1 部分)**

`workbench/backend/engine.py`:

```python
# -*- coding: utf-8 -*-
"""工作台后端 · 单图管线: 推理 → 测量 → 画线 → PNG。

数据流:
    上传图片 bytes
      → run_detection(model, img_bytes, imgsz): ultralytics 推理, 返回 objs
      → pick_contours(objs): 同类取面积最大, 得到 outer/inner 点集
      → measure_full.measure_all(outer, inner): Ch/Cw/αw/La
      → measure_run.draw_one(...): 画轮廓+测量线, 落临时 PNG
      → analyze_file(...): 组装 {status, sample, image, measures, time_cost}

模型由 app.py 在启动时加载一次(YOLO(models/best.onnx), ONNX Runtime CPU 后端),
作为参数传入本模块 —— 本模块不自己加载模型, 方便测试注入 FakeModel。
"""
import base64
import io
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent.parent      # C:\IndustrialYOLO
sys.path.insert(0, str(PROJECT / 'crimp_measure'))
sys.path.insert(0, str(PROJECT / 'supporting_angle' / 'src'))
sys.path.insert(0, str(PROJECT))

import geometry                                  # crimp_measure/geometry.py
from measure_full import measure_all             # crimp_measure/measure_full.py
import measure_run                               # 根目录 measure_run.py(draw_one)

CLASS_NAMES = {0: 'copper strands', 1: 'crimp border'}
CONF = 0.5
ALLOWED_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def run_detection(model, img_bytes, imgsz, conf=CONF):
    """单图推理。返回 [{'poly': (N,2) np.ndarray, 'cls': int, 'conf': float}]。

    图片 bytes 先落临时文件再喂 ultralytics(兼容中文文件名),
    推理完临时目录立即删除, 不落盘到项目目录。
    """
    tmp = Path(tempfile.mkdtemp(prefix='cwbench_'))
    try:
        img_path = tmp / f'{uuid.uuid4().hex}.jpg'
        img_path.write_bytes(img_bytes)
        results = model.predict(source=str(img_path), conf=conf, imgsz=imgsz)
        r = results[0]
        objs = []
        if r.masks is not None and len(r.boxes) > 0:
            for i in range(len(r.boxes)):
                objs.append({
                    'poly': np.asarray(r.masks.xy[i], dtype=float),
                    'cls': int(r.boxes.cls[i]),
                    'conf': float(r.boxes.conf[i]),
                })
        return objs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def pick_contours(objs):
    """同类多检框取面积最大者; 点数 <3 的多边形视为无效丢弃。
    返回 (outer, inner): 各自为 np.ndarray 或 None。"""
    outer = inner = None
    best_area = {0: -1.0, 1: -1.0}
    for o in objs:
        poly = o['poly']
        if poly.ndim != 2 or len(poly) < 3:
            continue
        area = geometry.polygon_area(poly)
        if area > best_area[o['cls']]:
            best_area[o['cls']] = area
            if o['cls'] == 1:
                outer = poly
            else:
                inner = poly
    return outer, inner
```

- [ ] **Step 6: 运行测试验证通过**

Run: `cd /c/IndustrialYOLO && .venv/Scripts/python.exe -m pytest workbench/backend/tests/test_engine.py -v`
Expected: 4 passed

- [ ] **Step 7: Commit**

```bash
cd /c/IndustrialYOLO
git add workbench/
git commit -m "feat: 工作台骨架 + 单图推理与轮廓选择(engine Task1)"
```

---

### Task 2: engine 全流程 analyze_file(测量 + 画线 + 状态分类)

**Files:**
- Modify: `workbench/backend/engine.py`(追加 `_image_data_uri`、`_measures_json`、`analyze_file`)
- Modify: `workbench/backend/tests/test_engine.py`(追加测试)

**Interfaces:**
- Consumes: `run_detection` / `pick_contours`(Task 1);`measure_full.measure_all(outer, inner)`(返回 `[{'name','value','unit','line','pass'}]`,line 为 np.ndarray;外轮廓坏时抛 `geometry.GeometryError`,其 `.status` 为原因字符串;**注意 inner 必须为点集,inner=None 会在 calculate_aw 内抛 ValueError,无内轮廓时改走 `_measures_without_inner`**);`measure_run.draw_one(stem, outer, inner, image_path, out_path, canvas_size)`(inner 可为 None;画完把 PNG 写到 out_path)
- Produces(Task 3 依赖):
  - `engine.analyze_file(model, file_bytes, filename, imgsz, conf=engine.CONF) -> dict`,键恒为 `status/sample/image/measures/time_cost/error`(见 spec 4.2,`measures` 的 line 已转 list、value 可为 null)

- [ ] **Step 1: 追加失败的测试**

追加到 `workbench/backend/tests/test_engine.py`:

```python
def test_analyze_file_ok():
    outer = rect_points(100, 40, 10, 10)
    inner = rect_points(50, 20, 35, 20)
    model = FakeModel(FakeResult([outer, inner], [1, 0], [0.9, 0.8]))
    res = engine.analyze_file(model, make_jpg_bytes(), '测试样本.jpg', imgsz=640)
    assert res['status'] == 'ok'
    assert res['sample'] == '测试样本'
    assert res['image'].startswith('data:image/png;base64,')
    assert [m['name'] for m in res['measures']] == ['Ch', 'Cw', 'αw', 'La']
    ch = res['measures'][0]['value']
    cw = res['measures'][1]['value']
    assert ch > 0 and cw > ch
    assert res['measures'][0]['pass'] is None
    assert res['measures'][0]['line'] is not None
    assert set(res['time_cost']) == {'detect_s', 'measure_s'}
    assert res['error'] is None


def test_analyze_file_no_detection():
    model = FakeModel(FakeResult([], [], []))
    jpg = make_jpg_bytes()
    res = engine.analyze_file(model, jpg, 'x.jpg', imgsz=640)
    assert res['status'] == 'no_detection'
    assert res['measures'] == []
    assert res['image'].startswith('data:image/jpeg;base64,')


def test_analyze_file_partial_without_inner():
    outer = rect_points(100, 40, 10, 10)
    model = FakeModel(FakeResult([outer], [1], [0.9]))
    res = engine.analyze_file(model, make_jpg_bytes(), 'x.jpg', imgsz=640)
    assert res['status'] == 'partial'
    assert res['measures'][0]['value'] > 0      # Ch 有值
    assert res['measures'][2]['value'] is None  # αw 无内轮廓


def test_analyze_file_geometry_error():
    collinear = np.array([[0, 0], [10, 0], [20, 0], [30, 0], [40, 0]], dtype=float)
    model = FakeModel(FakeResult([collinear], [1], [0.9]))
    res = engine.analyze_file(model, make_jpg_bytes(), 'x.jpg', imgsz=640)
    assert res['status'] == 'geometry_error'
    assert res['error'] == 'degenerate_hull'
    assert res['measures'] == []
```

- [ ] **Step 2: 运行测试验证失败**

Run: `cd /c/IndustrialYOLO && .venv/Scripts/python.exe -m pytest workbench/backend/tests/test_engine.py -v`
Expected: 4 个新用例 FAIL,`AttributeError: module 'engine' has no attribute 'analyze_file'`

- [ ] **Step 3: 追加实现到 engine.py**

```python
def _image_data_uri(img_bytes):
    """bytes → data URI, mime 由 PIL 识别(format 小写, jpeg 归一成 jpg)。"""
    with Image.open(io.BytesIO(img_bytes)) as im:
        fmt = (im.format or 'png').lower()
    mime = 'jpeg' if fmt == 'jpeg' else fmt
    return f'data:image/{mime};base64,' + base64.b64encode(img_bytes).decode('ascii')


def _measures_json(measures):
    """measure_all 的 line 是 np.ndarray, 转成 JSON 友好的 list。"""
    return [{**m, 'line': m['line'].tolist() if m.get('line') is not None else None}
            for m in measures]


def _measures_without_inner(outer):
    """无内轮廓(copper strands 未检出)时的降级测量: Ch/Cw 照常, αw/La 为 None。

    measure_all 内部的 calculate_aw 只接受点集、不接受 inner=None(实测抛
    ValueError: cannot reshape array of size 1 into shape (2)), 故这条分支
    不经过 measure_all; 数值口径与 measure_run._measure 的"只检出边框"分支一致
    (round(float(x), 2))。
    外轮廓坏时 measure_ch_cwm 抛 geometry.GeometryError, 由调用方转 geometry_error。
    """
    r = geometry.measure_ch_cwm(outer)
    return [
        {'name': 'Ch', 'value': round(float(r.ch), 2), 'unit': 'px',
         'line': r.rect.ch_line, 'pass': None},
        {'name': 'Cw', 'value': round(float(r.cwm), 2), 'unit': 'px',
         'line': r.rect.cwm_line, 'pass': None},
        {'name': 'αw', 'value': None, 'unit': 'deg', 'line': None, 'pass': None},
        {'name': 'La', 'value': None, 'unit': 'px', 'line': None, 'pass': None},
    ]


def analyze_file(model, file_bytes, filename, imgsz, conf=CONF):
    """一条龙: 推理 → 测量 → 画线 → 组装结果 dict。

    返回:
        {
          'status': 'ok' | 'partial' | 'no_detection' | 'geometry_error',
          'sample': 文件名去扩展名,
          'image':  data URI(PNG 结果图; no_detection / geometry_error 时为原图),
          'measures': [{name, value, unit, line, pass}, ...] 或 [],
          'time_cost': {'detect_s': float, 'measure_s': float},
          'error':   str(仅 geometry_error 有)
        }
    领域级失败一律转成 status, 不向调用方抛异常。
    """
    t0 = time.perf_counter()
    objs = run_detection(model, file_bytes, imgsz, conf=conf)
    detect_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    outer, inner = pick_contours(objs)
    if outer is None:
        return {'status': 'no_detection', 'sample': Path(filename).stem,
                'image': _image_data_uri(file_bytes), 'measures': [],
                'time_cost': {'detect_s': round(detect_s, 2), 'measure_s': 0.0},
                'error': None}

    try:
        # 无内轮廓时不能走 measure_all(calculate_aw 不接受 None), 走降级列表
        measures = (measure_all(outer, inner) if inner is not None
                    else _measures_without_inner(outer))
    except geometry.GeometryError as exc:
        return {'status': 'geometry_error', 'sample': Path(filename).stem,
                'image': _image_data_uri(file_bytes), 'measures': [],
                'time_cost': {'detect_s': round(detect_s, 2), 'measure_s': 0.0},
                'error': exc.status}

    # 画图: 原图 bytes 落临时文件, draw_one 输出 PNG 后读回, 临时目录立即删除
    tmp = Path(tempfile.mkdtemp(prefix='cwbench_'))
    try:
        orig_path = tmp / f'{Path(filename).stem}.jpg'
        orig_path.write_bytes(file_bytes)
        png_path = tmp / f'{Path(filename).stem}.png'
        with Image.open(io.BytesIO(file_bytes)) as im:
            w, h = im.size
        measure_run.draw_one(Path(filename).stem, outer, inner,
                             orig_path, png_path, canvas_size=(w, h))
        png_bytes = png_path.read_bytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    measure_s = time.perf_counter() - t1

    status = 'partial' if inner is None else 'ok'
    return {'status': status, 'sample': Path(filename).stem,
            'image': _image_data_uri(png_bytes),
            'measures': _measures_json(measures),
            'time_cost': {'detect_s': round(detect_s, 2),
                          'measure_s': round(measure_s, 2)},
            'error': None}
```

- [ ] **Step 4: 运行测试验证通过**

Run: `cd /c/IndustrialYOLO && .venv/Scripts/python.exe -m pytest workbench/backend/tests/test_engine.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
cd /c/IndustrialYOLO
git add workbench/backend/engine.py workbench/backend/tests/test_engine.py
git commit -m "feat: engine 一条龙 analyze_file(测量+画线+状态分类)"
```

---

### Task 3: FastAPI 后端 app.py

**Files:**
- Create: `workbench/backend/app.py`
- Test: `workbench/backend/tests/test_api.py`

**Interfaces:**
- Consumes: `engine.analyze_file`、`engine.ALLOWED_EXTS`(Task 2);`tests/fakes.py` 的 `FakeModel/FakeResult`(Task 1)
- Produces(前端依赖,契约见 spec 4.1/4.2):
  - `GET /api/health` → 200 `{'status': 'ok'}` / 503 `{'status': 'model_not_ready'}`
  - `POST /api/analyze`(multipart:`file` + `imgsz`)→ 200 result dict / 400 / 413 / 503
  - `workbench/frontend/dist` 存在时托管在 `/`(Task 4 构建后生效)

- [ ] **Step 1: 安装后端依赖**

```bash
cd /c/IndustrialYOLO
.venv/Scripts/python.exe -m pip install fastapi uvicorn python-multipart
```

- [ ] **Step 2: 写失败的测试**

`workbench/backend/tests/test_api.py`:

```python
# -*- coding: utf-8 -*-
# 注意: `import app` 拿到的是 app.py 这个 *模块*, 不是 FastAPI 实例。
# 因此 `TestClient(app)` 会 TypeError('module' object is not callable),
# `app.state` 会 AttributeError。模块名 `app` 保留不变
# (test_analyze_413_oversize 的 monkeypatch.setattr(app, 'MAX_UPLOAD_MB', ...) 必须打模块全局),
# ASGI 实例统一走模块属性 `app.app`。
import pytest
from fastapi.testclient import TestClient

import app
from fakes import FakeModel, FakeResult


@pytest.fixture(autouse=True)
def _reset_model():
    """每个用例结束后清掉 app.app.state.model, 避免用例间状态污染。"""
    yield
    if hasattr(app.app.state, 'model'):
        delattr(app.app.state, 'model')


client = TestClient(app.app)   # 不用 with, 不触发 lifespan → 模型不加载


def test_health_503_when_model_not_ready():
    r = client.get('/api/health')
    assert r.status_code == 503
    assert r.json()['status'] == 'model_not_ready'


def test_analyze_503_when_model_not_ready():
    r = client.post('/api/analyze', files={'file': ('x.jpg', b'xx', 'image/jpeg')})
    assert r.status_code == 503


def test_analyze_400_non_image_ext():
    app.app.state.model = FakeModel()
    r = client.post('/api/analyze', files={'file': ('x.txt', b'xx', 'text/plain')})
    assert r.status_code == 400
    assert '不支持' in r.json()['detail']


def test_analyze_413_oversize(monkeypatch):
    app.app.state.model = FakeModel()
    monkeypatch.setattr(app, 'MAX_UPLOAD_MB', 0.00001)   # 上限压到 ~10 字节
    r = client.post('/api/analyze', files={'file': ('x.jpg', b'x' * 100, 'image/jpeg')})
    assert r.status_code == 413


def test_analyze_ok_with_fake_model():
    import numpy as np

    def rect(w, h, dx=0, dy=0):
        return np.array([[dx, dy], [dx + w, dy], [dx + w, dy + h], [dx, dy + h]], dtype=float)

    app.app.state.model = FakeModel(FakeResult(
        [rect(100, 40, 10, 10), rect(50, 20, 35, 20)], [1, 0], [0.9, 0.8]))
    from io import BytesIO
    from PIL import Image
    buf = BytesIO()
    Image.new('RGB', (200, 120), (40, 40, 40)).save(buf, format='JPEG')
    r = client.post('/api/analyze', data={'imgsz': '640'},
                    files={'file': ('x.jpg', buf.getvalue(), 'image/jpeg')})
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'ok'
    assert [m['name'] for m in body['measures']] == ['Ch', 'Cw', 'αw', 'La']
    assert body['image'].startswith('data:image/png;base64,')


def test_health_ok_when_model_ready():
    app.app.state.model = FakeModel()
    assert client.get('/api/health').json() == {'status': 'ok'}
```

- [ ] **Step 3: 运行测试验证失败**

Run: `cd /c/IndustrialYOLO && .venv/Scripts/python.exe -m pytest workbench/backend/tests/test_api.py -v`
Expected: FAIL,`ModuleNotFoundError: No module named 'app'`

- [ ] **Step 4: 写 app.py**

`workbench/backend/app.py`:

```python
# -*- coding: utf-8 -*-
"""CrimpVision 工作台后端(FastAPI)。

职责:
  - 启动时加载一次模型(常驻内存), 存 app.state.model
  - POST /api/analyze: 一条龙 推理+测量+画图(同步 def 端点, FastAPI 自动丢线程池, 不阻塞事件循环)
  - GET /api/health: 模型就绪状态
  - 托管 workbench/frontend/dist(存在时), 演示一条命令

启动(必须在项目根目录, run_workbench.bat 已 cd):
  .venv\\Scripts\\python.exe -m uvicorn workbench.backend.app:app --port 8765
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from workbench.backend import engine

PROJECT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = PROJECT / 'models' / 'best.onnx'
DIST_DIR = PROJECT / 'workbench' / 'frontend' / 'dist'
MAX_UPLOAD_MB = 20
ALLOWED_EXTS = engine.ALLOWED_EXTS

log = logging.getLogger('workbench')


@asynccontextmanager
async def lifespan(app):
    if not MODEL_PATH.is_file():
        log.error('模型权重缺失: %s —— 先跑 _ssh_export_onnx.py 下载, 或手动放一个 .onnx 到此路径', MODEL_PATH)
        app.state.model = None
    else:
        try:
            from ultralytics import YOLO
            log.info('加载模型 %s(ONNX Runtime CPU)...', MODEL_PATH)
            app.state.model = YOLO(str(MODEL_PATH))
            log.info('模型就绪')
        except Exception:
            log.exception('模型加载失败')
            app.state.model = None
    yield


app = FastAPI(title='CrimpVision 工作台', lifespan=lifespan)


@app.get('/api/health')
def health():
    if getattr(app.state, 'model', None) is None:
        return JSONResponse({'status': 'model_not_ready'}, status_code=503)
    return {'status': 'ok'}


@app.post('/api/analyze')
def analyze(file: UploadFile = File(...), imgsz: int = Form(640)):
    if getattr(app.state, 'model', None) is None:
        raise HTTPException(503, '模型未就绪: models/best.onnx 不存在或加载失败')
    ext = Path(file.filename or '').suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(400, f'不支持的文件类型 {ext}, 请上传 jpg/png/bmp')
    content = file.file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f'文件超过 {MAX_UPLOAD_MB}MB 上限')
    try:
        return engine.analyze_file(app.state.model, content, file.filename, imgsz)
    except Exception:
        log.exception('analyze 未预期异常')
        raise HTTPException(500, '分析失败, 请查看后端窗口日志')


# 前端构建产物托管(开发时用 Vite dev server 不经过这里; 演示时构建一次)
if DIST_DIR.is_dir():
    app.mount('/', StaticFiles(directory=str(DIST_DIR), html=True), name='static')
```

- [ ] **Step 5: 运行测试验证通过**

Run: `cd /c/IndustrialYOLO && .venv/Scripts/python.exe -m pytest workbench/backend/tests/test_api.py -v`
Expected: 6 passed

- [ ] **Step 6: 全量跑后端测试确认无回归**

Run: `cd /c/IndustrialYOLO && .venv/Scripts/python.exe -m pytest workbench/backend/tests -v`
Expected: 14 passed(engine 8 + api 6)

- [ ] **Step 7: Commit**

```bash
cd /c/IndustrialYOLO
git add workbench/backend/app.py workbench/backend/tests/test_api.py
git commit -m "feat: FastAPI 后端(/api/health + /api/analyze + dist 托管)"
```

---

### Task 4: Vue 3 + Vite + Element Plus 前端单页

**Files:**
- Create: `workbench/frontend/package.json`、`vite.config.js`、`index.html`、`src/main.js`、`src/App.vue`

**Interfaces:**
- Consumes: `/api/analyze` 与 `/api/health` 契约(Task 3,见 spec 4.1/4.2)
- Produces: 构建产物 `workbench/frontend/dist/`(Task 5 的 .bat 依赖 `dist/index.html`)

- [ ] **Step 1: 写 package.json / vite.config.js / index.html / main.js**

`workbench/frontend/package.json`:

```json
{
  "name": "crimpvision-workbench-frontend",
  "private": true,
  "version": "0.1.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "element-plus": "^2.9.0",
    "vue": "^3.5.0"
  },
  "devDependencies": {
    "@vitejs/plugin-vue": "^6.0.0",
    "vite": "^7.0.0"
  }
}
```

`workbench/frontend/vite.config.js`:

```js
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// dev: npm run dev → http://localhost:5173, /api 代理到后端 8765
// build: npm run build → dist/, 由 FastAPI 托管(演示模式)
export default defineConfig({
  plugins: [vue()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8765'
    }
  }
})
```

`workbench/frontend/index.html`:

```html
<!DOCTYPE html>
<html lang="zh-CN">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>CrimpVision 压接智检工作台</title>
  </head>
  <body>
    <div id="app"></div>
    <script type="module" src="/src/main.js"></script>
  </body>
</html>
```

`workbench/frontend/src/main.js`:

```js
import { createApp } from 'vue'
import ElementPlus from 'element-plus'
import 'element-plus/dist/index.css'
import App from './App.vue'

createApp(App).use(ElementPlus).mount('#app')
```

- [ ] **Step 2: 写 App.vue(完整页面)**

`workbench/frontend/src/App.vue`:

```vue
<script setup>
import { ref } from 'vue'
import { ElMessage } from 'element-plus'

const analyzing = ref(false)
const result = ref(null)        // {sample, image, measures, status, time_cost, error}
const errorMsg = ref('')
const imgsz = ref(640)

const NAME_TEXT = { Ch: '压接高度 Ch', Cw: '可测压接宽度 Cw', αw: '支撑角 αw', La: '支撑间距 La' }

async function onFileChange(uploadFile) {
  const file = uploadFile.raw
  if (!file) return
  errorMsg.value = ''
  result.value = null
  analyzing.value = true
  const form = new FormData()
  form.append('file', file)
  form.append('imgsz', String(imgsz.value))
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), 120000)   // spec: 请求超时 120s
  try {
    const res = await fetch('/api/analyze', { method: 'POST', body: form, signal: ctrl.signal })
    if (!res.ok) {
      if (res.status === 400) throw new Error('请上传 jpg/png/bmp 图片')
      if (res.status === 413) throw new Error('文件超过 20MB,请压缩后重试')
      if (res.status === 503) throw new Error('模型未就绪:models/best.onnx 不存在或加载失败')
      throw new Error('后端错误(' + res.status + '),请查看后端窗口日志')
    }
    const data = await res.json()
    result.value = data
    if (data.status === 'no_detection') {
      ElMessage.warning('未检出端子轮廓,可切换 imgsz=1024 重试')
    }
  } catch (e) {
    if (e.name === 'AbortError') {
      errorMsg.value = '检测超时(120s),请重试'
    } else if (e instanceof TypeError) {
      errorMsg.value = '后端未启动或连接失败:请双击 run_workbench.bat'
    } else {
      errorMsg.value = e.message || '请求失败'
    }
    ElMessage.error(errorMsg.value)
  } finally {
    clearTimeout(timer)
    analyzing.value = false
  }
}

function fmtValue(m) {
  if (m.value === null || m.value === undefined) return 'N/A'
  return m.value + ' ' + m.unit
}

function exportCsv() {
  if (!result.value) return
  const m = Object.fromEntries(result.value.measures.map(x => [x.name, x]))
  const val = name => (m[name] && m[name].value != null) ? m[name].value : ''
  const rows = [
    ['sample', 'ch_px', 'cw_px', 'aw_deg', 'la_px', 'status'],
    [result.value.sample, val('Ch'), val('Cw'), val('αw'), val('La'),
     result.value.status === 'partial' ? 'ok_no_strands' : result.value.status]
  ]
  const csv = '\ufeff' + rows.map(r => r.join(',')).join('\r\n')
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = result.value.sample + '_measure.csv'
  a.click()
  URL.revokeObjectURL(a.href)
}
</script>

<template>
  <div class="page">
    <header class="topbar">
      <h1>CrimpVision 压接智检工作台</h1>
      <div class="top-actions">
        <el-radio-group v-model="imgsz" size="small">
          <el-radio-button :value="640">快 (imgsz 640)</el-radio-button>
          <el-radio-button :value="1024">细 (imgsz 1024)</el-radio-button>
        </el-radio-group>
        <el-upload :auto-upload="false" :show-file-list="false"
                   accept=".jpg,.jpeg,.png,.bmp" :on-change="onFileChange"
                   :disabled="analyzing">
          <el-button type="primary" :loading="analyzing">
            {{ analyzing ? '检测中…' : '上传图片检测' }}
          </el-button>
        </el-upload>
      </div>
    </header>

    <el-alert v-if="errorMsg" :title="errorMsg" type="error" show-icon closable
              @close="errorMsg = ''" class="err" />

    <el-row :gutter="16" class="main">
      <el-col :span="16">
        <el-card shadow="never" class="img-card" v-loading="analyzing"
                 element-loading-text="检测中(约 10 秒)…">
          <el-image v-if="result" :src="result.image" fit="contain" class="result-img" />
          <el-empty v-else description="上传一张压接截面原图开始检测" />
        </el-card>
      </el-col>
      <el-col :span="8">
        <el-card shadow="never">
          <template #header>测量数据面板</template>
          <el-empty v-if="!result" description="暂无结果" :image-size="60" />
          <template v-else>
            <el-descriptions :column="1" border size="small">
              <el-descriptions-item label="样本号">{{ result.sample }}</el-descriptions-item>
              <el-descriptions-item v-for="m in result.measures" :key="m.name"
                                    :label="NAME_TEXT[m.name]">
                <b>{{ fmtValue(m) }}</b>
              </el-descriptions-item>
              <el-descriptions-item label="状态">
                <el-tag :type="result.status === 'ok' ? 'success' : 'warning'" size="small">
                  {{ result.status }}
                </el-tag>
              </el-descriptions-item>
              <el-descriptions-item label="耗时">
                检测 {{ result.time_cost.detect_s }}s · 测量 {{ result.time_cost.measure_s }}s
              </el-descriptions-item>
            </el-descriptions>
            <p v-if="result.status === 'geometry_error'" class="err-text">
              几何失败:{{ result.error }}
            </p>
            <el-button type="success" class="export" @click="exportCsv"
                       :disabled="result.measures.length === 0">导出 CSV</el-button>
          </template>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<style scoped>
.page { padding: 16px 24px; background: #10141c; min-height: 100vh; }
.topbar { display: flex; justify-content: space-between; align-items: center; }
h1 { color: #e8ecf4; font-size: 20px; margin: 0; }
.top-actions { display: flex; gap: 12px; align-items: center; }
.err { margin: 12px 0; }
.main { margin-top: 12px; }
.img-card { min-height: 480px; }
.result-img { width: 100%; }
.export { width: 100%; margin-top: 12px; }
.err-text { color: #f56c6c; margin: 8px 0 0; font-size: 13px; }
</style>
```

- [ ] **Step 3: npm install 并构建**

```bash
cd /c/IndustrialYOLO/workbench/frontend
npm install
npm run build
```

Expected: `npm install` 成功(卡住/超时则先 `npm config set registry https://registry.npmmirror.com` 再装);`npm run build` 输出 `dist/` 目录含 `index.html`,无报错。

- [ ] **Step 4: 开发模式手验页面(不加载模型只看界面)**

```bash
# 终端 A: 起后端(模型不存在也行, 页面会提示 503)
cd /c/IndustrialYOLO
.venv/Scripts/python.exe -m uvicorn workbench.backend.app:app --port 8765
# 终端 B: 起前端 dev server
cd /c/IndustrialYOLO/workbench/frontend
npm run dev
```

浏览器开 `http://localhost:5173`。检查:
- 深色页面 + 顶部「上传图片检测」按钮 + imgsz 单选(快/细)
- 右侧「测量数据面板」卡片、左侧空态「上传一张压接截面原图开始检测」
- 上传任意 jpg → 若模型缺失,顶部出现红色 el-alert「模型未就绪…」(503 路径);若模型在,直接出结果
- 关闭后端 → 上传 → 红条「后端未启动或连接失败…」

- [ ] **Step 5: Commit**

```bash
cd /c/IndustrialYOLO
git add workbench/frontend/
git commit -m "feat: Vue3+Element Plus 工作台前端(上传/结果图/数据面板/CSV 导出)"
```

注:`workbench/frontend/node_modules` 与 `dist` 不要提交 —— 在 `.gitignore` 追加两行:

```
workbench/frontend/node_modules/
workbench/frontend/dist/
```

(若 `.gitignore` 已有 `node_modules/` 与 `dist/` 全局规则则无需追加,commit 前 `git status` 确认没有把这俩加进去。)

---

### Task 5: run_workbench.bat + 真机端到端验收

**Files:**
- Create: `workbench/run_workbench.bat`

**Interfaces:**
- Consumes: `models/best.onnx`、`workbench/frontend/dist/index.html`、uvicorn 包路径 `workbench.backend.app:app`
- Produces: 双击即可演示的入口

- [ ] **Step 1: 写 run_workbench.bat**

`workbench/run_workbench.bat`(编码 UTF-8,首行 `chcp 65001` 防中文乱码):

```bat
@echo off
chcp 65001 >nul
cd /d C:\IndustrialYOLO
if not exist "models\best.onnx" (
  echo [错误] 找不到 models\best.onnx
  echo 先运行 _ssh_export_onnx.py 从远程下载, 或手动把 .onnx 放到 models\ 目录
  pause
  exit /b 1
)
if not exist "workbench\frontend\dist\index.html" (
  echo [提示] 首次运行需要构建前端:
  echo   cd workbench\frontend
  echo   npm install
  echo   npm run build
  pause
  exit /b 1
)
start "CrimpVision 工作台后端" .venv\Scripts\python.exe -m uvicorn workbench.backend.app:app --host 127.0.0.1 --port 8765
timeout /t 4 /nobreak >nul
start "" http://127.0.0.1:8765
```

- [ ] **Step 2: 真机端到端验收(用真实模型 + 真实图)**

```bash
cd /c/IndustrialYOLO
.venv/Scripts/python.exe -m uvicorn workbench.backend.app:app --port 8765
```

等待日志出现「模型就绪」(加载约 3~5s),然后浏览器开 `http://127.0.0.1:8765`,逐条执行:

1. 上传 `new_images/3.11 913508公1 2#.jpg`(imgsz 640)→ 等待转圈结束(约 3~12s)
   - 左侧结果图:可见绿外轮廓、棕内轮廓、青色矩形、紫 Cw 线、橙 Ch 线、红 αw 线 + 左上角数值
   - 右侧面板:样本号、Ch/Cw 有 px 数值且 Cw > Ch、αw 为度数或 N/A、状态 `ok`、耗时两段
2. 切 imgsz=1024 重传同一张 → 出结果,轮廓比 640 更贴合(数值可能有小差异,属正常)
3. 点「导出 CSV」→ 下载 `<样本名>_measure.csv`,Excel 打开中文不乱码、列头为 sample/ch_px/cw_px/aw_deg/la_px/status
4. 上传一个 .txt 改名成 .jpg → 后端 400 → 页面红条「请上传 jpg/png/bmp 图片」
5. 断开网络(或关掉 AutoDL 相关)→ 重新上传一张 → 仍能出结果(证明纯本地)
6. 后端窗口无任何 traceback 刷屏(有则记录并修复)

任一步失败即修复后重跑,全部通过才算验收完成。

- [ ] **Step 3: 双击 bat 复验演示路径**

双击 `workbench/run_workbench.bat` → 自动起后端 + 开浏览器 → 重复 Step 2 的第 1 条(上传一张图出结果)即可。

- [ ] **Step 4: Commit**

```bash
cd /c/IndustrialYOLO
git add workbench/run_workbench.bat
git commit -m "feat: run_workbench.bat 演示启动入口"
```

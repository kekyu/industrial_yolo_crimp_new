# 压接端子 CH/CWM 批处理工具 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 subagent-driven-development（推荐）或 executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 从已有压接截面标注批量计算每个样本的压接高度 CH 和可测量压接宽度 CWM，输出 CSV 表格和核对图。

**架构：** 凸包 → 旋转卡壳求最小面积外接矩形 → 长边即 CWM、短边即 CH。几何计算是纯函数，与文件读写完全分离，因此可以脱离真实数据用合成几何体做单元测试。

**技术栈：** Python 3.12、numpy、Pillow、pytest。**不引入 opencv**（当前环境未安装，凸包和旋转卡壳手写）。

**规格：** `E:\yolo\crimp_measure\docs\design.md`

## 全局约束

- 只读 `crimp border` 类别，`copper strands` 不参与任何计算
- CH 定义为矩形**短边**，CWM 定义为矩形**长边**
- `scale`（mm/px）默认 `None`，为 `None` 时 `cwm_mm` / `ch_mm` 两列**留空**，不写 0
- CSV 编码必须是 `utf-8-sig`（带 BOM），保证 Excel 双击不乱码
- 单个样本失败**不中断整批**，该行写 `status`，其余照常计算
- 依赖仅 numpy / Pillow / pytest，不新增第三方包
- 所有路径以 `E:\yolo\crimp_measure\` 为项目根，代码里的路径不得写死绝对路径到模块内部（统一走 `config.py`）

> **关于版本控制：** `E:\yolo` 不是 git 仓库。任务 1 会在 `E:\yolo\crimp_measure\` 里单独 `git init`，让后续每个任务的 commit 步骤可用。如果不想让这个目录变成仓库，把每个任务末尾的 Commit 步骤跳过即可，其余照做。

---

## 文件结构

| 文件 | 职责 | 依赖 |
|---|---|---|
| `config.py` | 路径、类别名、class_id 映射、`DEFAULT_IMAGE_SIZE`、`DEFAULT_SCALE` 集中定义 | 无 |
| `geometry.py` | 凸包、最小外接矩形、CH/CWM 计算。纯函数，**不碰任何 IO** | numpy |
| `loader.py` | 读 labelme JSON / YOLO txt，统一成 `Sample` | json, numpy, config |
| `report.py` | 写 CSV | csv |
| `overlay.py` | 画核对图 | PIL |
| `measure.py` | 主流程 + 命令行入口，串起以上模块 | 以上全部 |
| `conftest.py` | 空文件，让 pytest 把项目根加进 `sys.path`，`tests/` 里才能 `import geometry` | — |
| `requirements.txt` | 依赖声明 | — |
| `tests/test_geometry.py` | 几何单元测试 | pytest, numpy |
| `tests/test_loader.py` | 标注读取测试 | pytest, numpy |

---

### 任务 1：项目骨架 + 凸包

**文件：**
- 创建：`E:\yolo\crimp_measure\config.py`
- 创建：`E:\yolo\crimp_measure\geometry.py`
- 创建：`E:\yolo\crimp_measure\conftest.py`
- 创建：`E:\yolo\crimp_measure\requirements.txt`
- 创建：`E:\yolo\crimp_measure\.gitignore`
- 创建：`E:\yolo\crimp_measure\tests\test_geometry.py`

- [x] **步骤 1：初始化项目目录和版本控制**

```bash
mkdir -p /e/yolo/crimp_measure/tests /e/yolo/crimp_measure/out
cd /e/yolo/crimp_measure
git init
```

- [x] **步骤 2：写 `requirements.txt` 和 `.gitignore`**

`requirements.txt`：
```
numpy>=2.0
Pillow>=10.0
pytest>=8.0
```

`.gitignore`：
```
__pycache__/
*.pyc
.pytest_cache/
out/
```

- [x] **步骤 3：写 `config.py`**

```python
# -*- coding: utf-8 -*-
"""集中定义路径、类别名和默认参数。改数据位置只改这个文件。"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = Path(r"E:\yolo\new")
LABELME_DIR = DATA_DIR / "labelme"
LABELS_DIR = DATA_DIR / "labels"
IMAGE_DIR = DATA_DIR / "pred_vis"
OUT_DIR = PROJECT_DIR / "out"

# 类别
CRIMP_LABEL = "crimp border"
STRANDS_LABEL = "copper strands"
# YOLO txt 里的 class_id 映射，实测确认：1 = crimp border，0 = copper strands
CRIMP_CLASS_ID = 1
CLASS_ID_TO_LABEL = {1: CRIMP_LABEL, 0: STRANDS_LABEL}

# 本批图统一 1027 x 770。txt 输入且找不到同名 labelme JSON 时用这个兜底。
# 设为 None 则退化为报 missing_image_size，不再兜底。
DEFAULT_IMAGE_SIZE = (1027, 770)

# 像素到毫米的换算系数（mm/px）。None = 不换算，只输出像素。
DEFAULT_SCALE = None
```

- [x] **步骤 4：写 `conftest.py`（空文件）**

```python
# 空文件。作用：让 pytest 把项目根目录加进 sys.path，
# 这样 tests/ 里的 `import geometry` 才能找到模块。
```

- [x] **步骤 5：编写失败的测试**

`tests/test_geometry.py`：

```python
# -*- coding: utf-8 -*-
import numpy as np
import pytest

import geometry


def test_convex_hull_drops_interior_points():
    # 正方形 + 一个内部点，凸包应该只剩 4 个顶点
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [5.0, 5.0]])
    hull = geometry.convex_hull(pts)
    assert len(hull) == 4


def test_convex_hull_of_collinear_points_raises():
    pts = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    with pytest.raises(ValueError):
        geometry.convex_hull(pts)


def test_convex_hull_rejects_too_few_points():
    with pytest.raises(ValueError):
        geometry.convex_hull(np.array([[0.0, 0.0], [1.0, 1.0]]))
```

- [x] **步骤 6：运行测试验证失败**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_geometry.py -v`
预期：FAIL，`ModuleNotFoundError: No module named 'geometry'`

- [x] **步骤 7：写 `geometry.py` 的异常类和 `convex_hull`**

```python
# -*- coding: utf-8 -*-
"""压接件轮廓的几何测量：凸包、最小面积外接矩形、CH/CWM。

纯几何计算，不做任何文件读写。所有函数只接受 numpy 数组。
"""
from dataclasses import dataclass

import numpy as np


class GeometryError(ValueError):
    """轮廓几何无法计算。status 说明原因，供调用方写进 CSV。

    继承 ValueError，这样 `pytest.raises(ValueError)` 和
    `except GeometryError` 两种用法都能工作。
    """

    def __init__(self, status):
        super().__init__(status)
        self.status = status


def convex_hull(points):
    """Andrew 单调链求凸包。

    参数：points (N, 2) 像素坐标
    返回：(M, 2) 凸包顶点，逆时针或顺时针顺序，首尾不重复
    抛出：GeometryError("too_few_points") / GeometryError("degenerate_hull")
    """
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise GeometryError("too_few_points")

    uniq = np.unique(pts, axis=0)
    if len(uniq) < 3:
        raise GeometryError("too_few_points")

    order = np.lexsort((uniq[:, 1], uniq[:, 0]))
    p = uniq[order]

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2:
                o, a = h[-2], h[-1]
                cross = (a[0] - o[0]) * (q[1] - o[1]) - (a[1] - o[1]) * (q[0] - o[0])
                if cross <= 0:
                    h.pop()
                else:
                    break
            h.append(q)
        return h

    lower = half(p)
    upper = half(p[::-1])
    hull = np.array(lower[:-1] + upper[:-1], float)

    if len(hull) < 3:
        raise GeometryError("degenerate_hull")
    return hull
```

- [x] **步骤 8：运行测试验证通过**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_geometry.py -v`
预期：3 passed

- [x] **步骤 9：Commit**

```bash
cd /e/yolo/crimp_measure
git add config.py geometry.py conftest.py requirements.txt .gitignore tests/test_geometry.py
git commit -m "feat: 项目骨架与凸包实现"
```

---

### 任务 2：最小面积外接矩形

**文件：**
- 修改：`E:\yolo\crimp_measure\geometry.py`（追加代码）
- 修改：`E:\yolo\crimp_measure\tests\test_geometry.py`（追加测试）

- [x] **步骤 1：编写失败的测试**

追加到 `tests/test_geometry.py`：

```python
def rect_points(w, h, angle_deg=0.0):
    """生成一个 w x h 矩形的 4 个顶点，可整体旋转。"""
    pts = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return pts @ rot.T


def test_min_area_rect_axis_aligned():
    rect = geometry.min_area_rect(geometry.convex_hull(rect_points(100, 60)))
    assert rect.long_side == pytest.approx(100, rel=1e-6)
    assert rect.short_side == pytest.approx(60, rel=1e-6)


def test_min_area_rect_is_rotation_invariant():
    # 旋转不变性是这个口径存在的理由，容差取到 1e-6 而不是规格里的 0.5%
    base = geometry.min_area_rect(geometry.convex_hull(rect_points(100, 60)))
    for ang in (30.0, 75.0, -42.0, 137.0):
        rect = geometry.min_area_rect(geometry.convex_hull(rect_points(100, 60, ang)))
        assert rect.long_side == pytest.approx(base.long_side, rel=1e-6)
        assert rect.short_side == pytest.approx(base.short_side, rel=1e-6)


def test_min_area_rect_square():
    rect = geometry.min_area_rect(geometry.convex_hull(rect_points(80, 80)))
    assert rect.long_side == pytest.approx(80, rel=1e-6)
    assert rect.short_side == pytest.approx(80, rel=1e-6)


def test_min_area_rect_angle_of_long_side():
    # 长边水平时 angle_deg 应为 0
    rect = geometry.min_area_rect(geometry.convex_hull(rect_points(100, 60)))
    assert rect.angle_deg == pytest.approx(0.0, abs=1e-6)


def test_measurement_lines_span_the_right_sides():
    rect = geometry.min_area_rect(geometry.convex_hull(rect_points(100, 60)))
    cwm_len = float(np.hypot(*(rect.cwm_line[1] - rect.cwm_line[0])))
    ch_len = float(np.hypot(*(rect.ch_line[1] - rect.ch_line[0])))
    assert cwm_len == pytest.approx(100, rel=1e-6)
    assert ch_len == pytest.approx(60, rel=1e-6)
    # 两条测量线必须互相垂直
    v1 = rect.cwm_line[1] - rect.cwm_line[0]
    v2 = rect.ch_line[1] - rect.ch_line[0]
    assert float(v1 @ v2) == pytest.approx(0.0, abs=1e-6)
```

- [x] **步骤 2：运行测试验证失败**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_geometry.py -v`
预期：FAIL，`AttributeError: module 'geometry' has no attribute 'min_area_rect'`

- [x] **步骤 3：写最少实现代码**

追加到 `geometry.py`：

```python
@dataclass
class Rect:
    """最小面积外接矩形。"""
    corners: np.ndarray    # (4, 2) 四个角点，逆时针顺序
    long_side: float       # 长边长度
    short_side: float      # 短边长度
    angle_deg: float       # 长边方向相对图像水平轴的夹角，范围 (-90, 90]
    area: float
    cwm_line: np.ndarray    # (2, 2) CWM 测量线两端点，跨越长边方向，长度 == long_side
    ch_line: np.ndarray    # (2, 2) CH 测量线两端点，跨越短边方向，长度 == short_side


def min_area_rect(hull):
    """旋转卡壳求最小面积外接矩形。

    参数：hull (M, 2) 凸包顶点（必须是凸包，不能是原始轮廓）
    返回：Rect
    """
    hull = np.asarray(hull, float)
    n = len(hull)
    best = None

    for i in range(n):
        edge = hull[(i + 1) % n] - hull[i]
        length = float(np.hypot(edge[0], edge[1]))
        if length < 1e-9:
            continue
        u = edge / length                    # 沿这条边的单位向量
        v = np.array([-u[1], u[0]])          # 垂直方向
        rel = hull - hull[i]
        a = rel @ u
        b = rel @ v
        a0, a1 = float(a.min()), float(a.max())
        b0, b1 = float(b.min()), float(b.max())
        w = a1 - a0
        h = b1 - b0
        # 减去容差是为了让先遇到的等价解胜出，保证结果可复现
        if best is None or w * h < best[0] - 1e-9:
            best = (w * h, u, v, a0, a1, b0, b1, hull[i].copy())

    area, u, v, a0, a1, b0, b1, origin = best

    corners = np.array([
        origin + a0 * u + b0 * v,
        origin + a1 * u + b0 * v,
        origin + a1 * u + b1 * v,
        origin + a0 * u + b1 * v,
    ])

    w = a1 - a0      # u 方向跨度
    h = b1 - b0      # v 方向跨度

    # a 侧中点连线跨越 u 方向，长度 = w；b 侧中点连线跨越 v 方向，长度 = h
    a_mid = np.array([origin + a0 * u + (b0 + b1) / 2 * v,
                      origin + a1 * u + (b0 + b1) / 2 * v])
    b_mid = np.array([origin + (a0 + a1) / 2 * u + b0 * v,
                      origin + (a0 + a1) / 2 * u + b1 * v])

    if w >= h:
        long_side, short_side = w, h
        cwm_line, ch_line = a_mid, b_mid
        angle = np.degrees(np.arctan2(u[1], u[0]))
    else:
        long_side, short_side = h, w
        cwm_line, ch_line = b_mid, a_mid
        angle = np.degrees(np.arctan2(v[1], v[0]))

    # 归一化到 (-90, 90]
    while angle > 90:
        angle -= 180
    while angle <= -90:
        angle += 180

    return Rect(corners=corners, long_side=long_side, short_side=short_side,
                angle_deg=float(angle), area=float(area),
                cwm_line=cwm_line, ch_line=ch_line)
```

- [x] **步骤 4：运行测试验证通过**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_geometry.py -v`
预期：8 passed

- [x] **步骤 5：Commit**

```bash
cd /e/yolo/crimp_measure
git add geometry.py tests/test_geometry.py
git commit -m "feat: 旋转卡壳求最小面积外接矩形"
```

---

### 任务 3：`measure_ch_cwm` 组装与退化输入

**文件：**
- 修改：`E:\yolo\crimp_measure\geometry.py`（追加代码）
- 修改：`E:\yolo\crimp_measure\tests\test_geometry.py`（追加测试）

- [x] **步骤 1：编写失败的测试**

追加到 `tests/test_geometry.py`：

```python
def test_measure_axis_aligned_rectangle():
    r = geometry.measure_ch_cwm(rect_points(100, 60))
    assert r.cwm == pytest.approx(100, rel=1e-6)
    assert r.ch == pytest.approx(60, rel=1e-6)
    assert r.n_points == 4


def test_measure_rotation_invariance():
    # 规格第八节的核心用例：换个角度摆放，测出来必须一样
    base = geometry.measure_ch_cwm(rect_points(100, 60))
    for ang in (30.0, 75.0, -42.0):
        r = geometry.measure_ch_cwm(rect_points(100, 60, ang))
        assert r.cwm == pytest.approx(base.cwm, rel=1e-6)
        assert r.ch == pytest.approx(base.ch, rel=1e-6)


def test_measure_square():
    r = geometry.measure_ch_cwm(rect_points(80, 80))
    assert r.ch == pytest.approx(80, rel=1e-6)
    assert r.cwm == pytest.approx(80, rel=1e-6)


def test_measure_regular_polygon_is_isotropic():
    n = 64
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([60 * np.cos(t), 60 * np.sin(t)])
    r = geometry.measure_ch_cwm(pts)
    assert r.ch == pytest.approx(r.cwm, rel=0.01)
    assert r.ch == pytest.approx(120, rel=0.01)


def test_measure_fill_ratio_is_one_for_rectangle():
    r = geometry.measure_ch_cwm(rect_points(100, 60))
    assert r.fill_ratio == pytest.approx(1.0, rel=1e-6)


def test_measure_fill_ratio_above_one_for_round_shape():
    n = 64
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([60 * np.cos(t), 60 * np.sin(t)])
    r = geometry.measure_ch_cwm(pts)
    assert r.fill_ratio > 1.0


def test_measure_too_few_points():
    with pytest.raises(ValueError) as e:
        geometry.measure_ch_cwm(np.array([[0.0, 0.0], [1.0, 1.0]]))
    assert e.value.status == "too_few_points"


def test_measure_collinear_points():
    pts = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    with pytest.raises(ValueError) as e:
        geometry.measure_ch_cwm(pts)
    assert e.value.status == "degenerate_hull"


def test_measure_real_label_smoke():
    import json
    import config

    files = sorted(config.LABELME_DIR.glob("*.json"))
    assert files, "找不到标注文件，检查 config.LABELME_DIR"
    raw = json.loads(files[0].read_text(encoding="utf-8"))
    shape = [s for s in raw["shapes"] if s["label"] == config.CRIMP_LABEL][0]
    r = geometry.measure_ch_cwm(np.asarray(shape["points"], float))
    assert r.cwm > 0 and r.ch > 0
    assert r.cwm > r.ch              # 压接件是扁的，宽度必然大于高度
    assert r.fill_ratio >= 1.0
```

- [x] **步骤 2：运行测试验证失败**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_geometry.py -v`
预期：FAIL，`AttributeError: module 'geometry' has no attribute 'measure_ch_cwm'`

- [x] **步骤 3：写最少实现代码**

追加到 `geometry.py`：

```python
@dataclass
class MeasureResult:
    """一个样本的测量结果。ch / cwm 单位为像素。"""
    cwm: float
    ch: float
    angle_deg: float
    fill_ratio: float
    n_points: int
    rect: Rect


def polygon_area(poly):
    """鞋带公式求多边形面积（取绝对值，不依赖顶点方向）。"""
    poly = np.asarray(poly, float)
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def measure_ch_cwm(points):
    """从 crimp border 轮廓顶点算出 CH 和 CWM。

    参数：points (N, 2) 像素坐标，未排序、未去重都可以
    返回：MeasureResult
    抛出：GeometryError
    """
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise GeometryError("too_few_points")

    hull = convex_hull(pts)
    rect = min_area_rect(hull)

    hull_area = polygon_area(hull)
    if hull_area <= 1e-9:
        raise GeometryError("degenerate_hull")

    return MeasureResult(
        cwm=rect.long_side,          # CWM = 长边
        ch=rect.short_side,         # CH = 短边
        angle_deg=rect.angle_deg,
        fill_ratio=rect.area / hull_area,
        n_points=len(pts),
        rect=rect,
    )
```

- [x] **步骤 4：运行测试验证通过**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_geometry.py -v`
预期：17 passed

- [x] **步骤 5：Commit**

```bash
cd /e/yolo/crimp_measure
git add geometry.py tests/test_geometry.py
git commit -m "feat: measure_ch_cwm 组装与退化输入处理"
```

---

### 任务 4：读 labelme JSON

**文件：**
- 创建：`E:\yolo\crimp_measure\loader.py`
- 创建：`E:\yolo\crimp_measure\tests\test_loader.py`

- [x] **步骤 1：编写失败的测试**

`tests/test_loader.py`：

```python
# -*- coding: utf-8 -*-
import json

import numpy as np
import pytest

import config
import loader


def test_load_labelme_real_file():
    f = sorted(config.LABELME_DIR.glob("*.json"))[0]
    s = loader.load_labelme(f, image_dir=config.IMAGE_DIR)
    assert s.name == f.stem
    assert s.points.ndim == 2 and s.points.shape[1] == 2
    assert len(s.points) >= 3
    assert s.image_width == 1027
    assert s.image_height == 770
    assert s.image_path is not None and s.image_path.exists()


def test_load_labelme_picks_crimp_border_not_strands():
    f = sorted(config.LABELME_DIR.glob("*.json"))[0]
    raw = json.loads(f.read_text(encoding="utf-8"))
    expected = len([s for s in raw["shapes"] if s["label"] == config.CRIMP_LABEL][0]["points"])
    s = loader.load_labelme(f)
    assert len(s.points) == expected


def test_load_labelme_missing_crimp_border(tmp_path):
    p = tmp_path / "only_strands.json"
    p.write_text(json.dumps({
        "shapes": [{"label": config.STRANDS_LABEL, "points": [[0, 0], [1, 0], [1, 1]]}],
        "imageWidth": 10, "imageHeight": 10,
    }), encoding="utf-8")
    with pytest.raises(loader.SampleError) as e:
        loader.load_labelme(p)
    assert e.value.status == "missing_crimp_border"


def test_load_labelme_too_few_points(tmp_path):
    p = tmp_path / "tiny.json"
    p.write_text(json.dumps({
        "shapes": [{"label": config.CRIMP_LABEL, "points": [[0, 0], [1, 1]]}],
        "imageWidth": 10, "imageHeight": 10,
    }), encoding="utf-8")
    with pytest.raises(loader.SampleError) as e:
        loader.load_labelme(p)
    assert e.value.status == "too_few_points"


def test_load_labelme_missing_image_returns_none_path(tmp_path):
    p = tmp_path / "nofoto.json"
    p.write_text(json.dumps({
        "shapes": [{"label": config.CRIMP_LABEL, "points": [[0, 0], [9, 0], [9, 9]]}],
        "imageWidth": 10, "imageHeight": 10,
    }), encoding="utf-8")
    s = loader.load_labelme(p, image_dir=tmp_path)
    assert s.image_path is None       # 找不到底图不该报错，只是没有核对图
    assert s.points.shape == (3, 2)
```

- [x] **步骤 2：运行测试验证失败**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_loader.py -v`
预期：FAIL，`ModuleNotFoundError: No module named 'loader'`

- [x] **步骤 3：写最少实现代码**

`loader.py`：

```python
# -*- coding: utf-8 -*-
"""读取标注文件，统一成 Sample。不包含任何几何计算。"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config


class SampleError(Exception):
    """标注文件读不出可用轮廓。status 说明原因，供调用方写进 CSV。"""

    def __init__(self, status):
        super().__init__(status)
        self.status = status


@dataclass
class Sample:
    name: str                    # 样本名，标注文件名去掉扩展名
    points: np.ndarray           # (N, 2) 像素坐标
    image_width: int | None
    image_height: int | None
    image_path: Path | None      # 核对图底图；找不到时为 None


def _find_image(name, image_dir):
    """在 image_dir 下找同名底图，优先 .jpg，其次 .png。找不到返回 None。"""
    if image_dir is None:
        return None
    for ext in (".jpg", ".png"):
        cand = Path(image_dir) / (name + ext)
        if cand.exists():
            return cand
    return None


def load_labelme(path, image_dir=None):
    """读 labelme JSON。坐标已是像素值，不需要图像尺寸参与计算。"""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    shapes = [s for s in raw.get("shapes", []) if s.get("label") == config.CRIMP_LABEL]
    if not shapes:
        raise SampleError("missing_crimp_border")

    # 一份标注里若有多个 crimp border，取顶点最多的那个
    shape = max(shapes, key=lambda s: len(s.get("points", [])))
    points = np.asarray(shape.get("points", []), float)
    if points.ndim != 2 or len(points) < 3:
        raise SampleError("too_few_points")

    name = path.stem
    return Sample(
        name=name,
        points=points,
        image_width=raw.get("imageWidth"),
        image_height=raw.get("imageHeight"),
        image_path=_find_image(name, image_dir),
    )
```

- [x] **步骤 4：运行测试验证通过**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_loader.py -v`
预期：5 passed

- [x] **步骤 5：Commit**

```bash
cd /e/yolo/crimp_measure
git add loader.py tests/test_loader.py
git commit -m "feat: 读取 labelme JSON 标注"
```

---

### 任务 5：读 YOLO txt

**文件：**
- 修改：`E:\yolo\crimp_measure\loader.py`（追加代码）
- 修改：`E:\yolo\crimp_measure\tests\test_loader.py`（追加测试）

- [x] **步骤 1：编写失败的测试**

追加到 `tests/test_loader.py`：

```python
def test_load_yolo_txt_real_file():
    f = sorted(config.LABELS_DIR.glob("*.txt"))[0]
    s = loader.load_yolo_txt(f, image_dir=config.IMAGE_DIR, labelme_dir=config.LABELME_DIR)
    assert s.name == f.stem
    assert len(s.points) >= 3
    # 归一化坐标还原成像素后必须落在图像范围内
    assert s.points[:, 0].min() >= 0 and s.points[:, 0].max() <= 1027
    assert s.points[:, 1].min() >= 0 and s.points[:, 1].max() <= 770


def test_load_yolo_txt_matches_labelme_point_count():
    # txt 和 json 是同一次标注导出的，crimp border 的点数必须一致
    txt = sorted(config.LABELS_DIR.glob("*.txt"))[0]
    js = config.LABELME_DIR / (txt.stem + ".json")
    assert js.exists()
    raw = json.loads(js.read_text(encoding="utf-8"))
    expected = len([s for s in raw["shapes"] if s["label"] == config.CRIMP_LABEL][0]["points"])
    s = loader.load_yolo_txt(txt, labelme_dir=config.LABELME_DIR)
    assert len(s.points) == expected


def test_load_yolo_txt_uses_class_id_1_for_crimp():
    # class_id 1 = crimp border。构造一个只有 class 0 的文件，必须报 missing。
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.txt"
        p.write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n", encoding="utf-8")
        with pytest.raises(loader.SampleError) as e:
            loader.load_yolo_txt(p, image_size=(100, 100))
        assert e.value.status == "missing_crimp_border"


def test_load_yolo_txt_missing_image_size():
    # DEFAULT_IMAGE_SIZE 拿不到、又没同名 json 时，必须报 missing_image_size
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.txt"
        p.write_text("1 0.1 0.1 0.2 0.1 0.2 0.2\n", encoding="utf-8")
        with pytest.raises(loader.SampleError) as e:
            loader.load_yolo_txt(p, image_size=None, default_size=None)
        assert e.value.status == "missing_image_size"
```

同时把 `tests/test_loader.py` 的 import 区改成下面这样（新增 `from pathlib import Path`，上面两个用例里的 `Path(d)` 需要它）：

```python
# -*- coding: utf-8 -*-
import json
from pathlib import Path

import numpy as np
import pytest

import config
import loader
```

- [x] **步骤 2：运行测试验证失败**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_loader.py -v`
预期：FAIL，`AttributeError: module 'loader' has no attribute 'load_yolo_txt'`

- [x] **步骤 3：写最少实现代码**

追加到 `loader.py`：

```python
def load_yolo_txt(path, image_dir=None, labelme_dir=None,
                  image_size=None, default_size="config"):
    """读 YOLO-seg txt。坐标是归一化的，必须还原成像素。

    图像尺寸取值顺序：
      1. 同名 labelme JSON 的 imageWidth / imageHeight
      2. 显式传入的 image_size
      3. config.DEFAULT_IMAGE_SIZE
    都拿不到则抛 SampleError("missing_image_size")。
    """
    path = Path(path)
    name = path.stem

    width = height = None
    if labelme_dir is not None:
        js = Path(labelme_dir) / (name + ".json")
        if js.exists():
            raw = json.loads(js.read_text(encoding="utf-8"))
            width = raw.get("imageWidth")
            height = raw.get("imageHeight")

    if width is None or height is None:
        fallback = image_size
        if fallback is None and default_size == "config":
            fallback = config.DEFAULT_IMAGE_SIZE
        if fallback:
            width, height = fallback

    if not width or not height:
        raise SampleError("missing_image_size")

    polygons = []
    for line in path.read_text(encoding="utf-8").splitlines():
        tok = line.split()
        # YOLO-seg 格式：class_id x1 y1 x2 y2 ...，至少 3 个点才是有效多边形
        if len(tok) < 7:
            continue
        if int(float(tok[0])) != config.CRIMP_CLASS_ID:
            continue
        coords = np.asarray(tok[1:], float).reshape(-1, 2)
        if len(coords) >= 3:
            polygons.append(coords)

    if not polygons:
        raise SampleError("missing_crimp_border")

    coords = max(polygons, key=len)
    points = np.column_stack([coords[:, 0] * width, coords[:, 1] * height])

    return Sample(
        name=name,
        points=points,
        image_width=int(width),
        image_height=int(height),
        image_path=_find_image(name, image_dir),
    )
```

- [x] **步骤 4：运行测试验证通过**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_loader.py -v`
预期：9 passed

- [x] **步骤 5：Commit**

```bash
cd /e/yolo/crimp_measure
git add loader.py tests/test_loader.py
git commit -m "feat: 读取 YOLO-seg txt 标注"
```

---

### 任务 6：写 CSV

**文件：**
- 创建：`E:\yolo\crimp_measure\report.py`
- 创建：`E:\yolo\crimp_measure\tests\test_report.py`

- [x] **步骤 1：编写失败的测试**

`tests/test_report.py`：

```python
# -*- coding: utf-8 -*-
import csv

import report


def make_row(**over):
    row = {
        "sample": "a", "cwm_px": 340.12, "ch_px": 223.45,
        "cwm_mm": "", "ch_mm": "",
        "angle_deg": -11.3, "fill_ratio": 1.234,
        "n_points": 172, "status": "ok",
    }
    row.update(over)
    return row


def test_write_csv_header_and_encoding(tmp_path):
    p = tmp_path / "result.csv"
    report.write_csv([make_row()], p)
    raw = p.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "CSV 必须是 utf-8-sig，否则 Excel 打开乱码"


def test_write_csv_columns_in_order(tmp_path):
    p = tmp_path / "result.csv"
    report.write_csv([make_row()], p)
    with p.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    assert header == report.FIELDS
    assert header == ["sample", "cwm_px", "ch_px", "cwm_mm", "ch_mm",
                      "angle_deg", "fill_ratio", "n_points", "status"]


def test_write_csv_blank_mm_when_no_scale(tmp_path):
    p = tmp_path / "result.csv"
    report.write_csv([make_row()], p)
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["cwm_mm"] == ""       # 没有标定就必须留空，不能写 0
    assert rows[0]["ch_mm"] == ""


def test_write_csv_failed_row(tmp_path):
    p = tmp_path / "result.csv"
    report.write_csv([make_row(cwm_px="", ch_px="", angle_deg="",
                               fill_ratio="", n_points="",
                               status="missing_crimp_border")], p)
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["status"] == "missing_crimp_border"
    assert rows[0]["cwm_px"] == ""


def test_write_csv_creates_parent_dir(tmp_path):
    p = tmp_path / "deep" / "nested" / "result.csv"
    report.write_csv([make_row()], p)
    assert p.exists()
```

- [x] **步骤 2：运行测试验证失败**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_report.py -v`
预期：FAIL，`ModuleNotFoundError: No module named 'report'`

- [x] **步骤 3：写最少实现代码**

`report.py`：

```python
# -*- coding: utf-8 -*-
"""把测量结果写成 CSV。只负责文件输出，不做计算。"""
import csv
from pathlib import Path

FIELDS = ["sample", "cwm_px", "ch_px", "cwm_mm", "ch_mm",
          "angle_deg", "fill_ratio", "n_points", "status"]


def write_csv(rows, path):
    """写 CSV。rows 是 dict 列表，缺失的列自动留空。

    编码固定为 utf-8-sig（带 BOM），保证 Excel 直接双击不乱码。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k, ""))
                             for k in FIELDS})
```

- [x] **步骤 4：运行测试验证通过**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_report.py -v`
预期：5 passed

- [x] **步骤 5：Commit**

```bash
cd /e/yolo/crimp_measure
git add report.py tests/test_report.py
git commit -m "feat: CSV 输出（utf-8-sig）"
```

---

### 任务 7：画核对图

**文件：**
- 创建：`E:\yolo\crimp_measure\overlay.py`
- 创建：`E:\yolo\crimp_measure\tests\test_overlay.py`

- [x] **步骤 1：编写失败的测试**

`tests/test_overlay.py`：

```python
# -*- coding: utf-8 -*-
import numpy as np
from PIL import Image
import pytest

import geometry
import overlay


def rect_points(w, h, angle_deg=0.0):
    pts = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return pts @ rot.T


def make_image(path, size=(300, 200)):
    Image.new("RGB", size, (40, 40, 40)).save(path)
    return path


def test_draw_overlay_writes_image_with_same_size(tmp_path):
    src = make_image(tmp_path / "in.jpg", (300, 200))
    result = geometry.measure_ch_cwm(rect_points(100, 60) + 80)
    out = tmp_path / "out.png"
    overlay.draw_overlay(src, result, out, label="sample_a")
    assert out.exists()
    assert Image.open(out).size == (300, 200)


def test_draw_overlay_returns_out_path(tmp_path):
    src = make_image(tmp_path / "in.jpg")
    result = geometry.measure_ch_cwm(rect_points(100, 60) + 80)
    out = tmp_path / "out.png"
    returned = overlay.draw_overlay(src, result, out, label="s")
    assert returned == out


def test_draw_overlay_changes_pixels_inside_rect(tmp_path):
    src = make_image(tmp_path / "in.jpg", (300, 200))
    result = geometry.measure_ch_cwm(rect_points(100, 60) + 80)
    out = tmp_path / "out.png"
    overlay.draw_overlay(src, result, out, label="s")
    before = np.asarray(Image.open(src).convert("RGB"))
    after = np.asarray(Image.open(out).convert("RGB"))
    assert not np.array_equal(before, after), "核对图上必须画出了东西"


def test_draw_overlay_creates_parent_dir(tmp_path):
    src = make_image(tmp_path / "in.jpg")
    result = geometry.measure_ch_cwm(rect_points(100, 60) + 80)
    out = tmp_path / "deep" / "out.png"
    overlay.draw_overlay(src, result, out, label="s")
    assert out.exists()
```

- [x] **步骤 2：运行测试验证失败**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_overlay.py -v`
预期：FAIL，`ModuleNotFoundError: No module named 'overlay'`

- [x] **步骤 3：写最少实现代码**

`overlay.py`：

```python
# -*- coding: utf-8 -*-
"""在底图上叠加外接矩形和 CH/CWM 测量线，用于人工核对。"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RECT_COLOR = (0, 220, 255)
CWM_COLOR = (255, 0, 255)
CH_COLOR = (0, 200, 120)
TEXT_COLOR = (255, 255, 255)

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
]
FONT_SIZE = 22


def _load_font():
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, FONT_SIZE)
        except OSError:
            continue
    return ImageFont.load_default()


def _line(draw, seg, color, width):
    draw.line([tuple(seg[0]), tuple(seg[1])], fill=color, width=width)


def draw_overlay(image_path, result, out_path, label=""):
    """把测量结果画到底图上并保存。

    参数：
      image_path 底图路径
      result     geometry.MeasureResult
      out_path   输出 png 路径
      label      左上角显示的样本名
    返回：out_path
    """
    image_path = Path(image_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    corners = result.rect.corners
    draw.line([tuple(p) for p in corners] + [tuple(corners[0])],
              fill=RECT_COLOR, width=3)
    _line(draw, result.rect.cwm_line, CWM_COLOR, 3)
    _line(draw, result.rect.ch_line, CH_COLOR, 3)

    font = _load_font()
    lines = [label,
             "CWM %.1f px" % result.cwm,
             "CH %.1f px" % result.ch]
    for i, text in enumerate(lines):
        draw.text((12, 10 + i * 26), text, fill=TEXT_COLOR, font=font,
                  stroke_width=3, stroke_fill=(0, 0, 0))

    img.save(out_path)
    return out_path
```

- [x] **步骤 4：运行测试验证通过**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_overlay.py -v`
预期：4 passed

- [x] **步骤 5：Commit**

```bash
cd /e/yolo/crimp_measure
git add overlay.py tests/test_overlay.py
git commit -m "feat: 核对图叠加绘制"
```

---

### 任务 8：主流程与命令行入口

**文件：**
- 创建：`E:\yolo\crimp_measure\measure.py`
- 创建：`E:\yolo\crimp_measure\tests\test_measure.py`

- [x] **步骤 1：编写失败的测试**

`tests/test_measure.py`：

```python
# -*- coding: utf-8 -*-
import csv
import json

import config
import measure


def test_run_labelme_subset(tmp_path):
    # 只取前 3 个标注跑，避免测试太慢
    files = sorted(config.LABELME_DIR.glob("*.json"))[:3]
    assert len(files) == 3

    rows = measure.run(
        input_paths=files,
        fmt="labelme",
        out_dir=tmp_path,
        image_dir=config.IMAGE_DIR,
        draw=True,
    )

    assert len(rows) == 3
    for row in rows:
        assert row["status"] == "ok"
        assert row["cwm_px"] > row["ch_px"] > 0
        assert row["cwm_mm"] == "" and row["ch_mm"] == ""   # scale 为 None 必须留空
        assert row["fill_ratio"] >= 1.0
    assert (tmp_path / "result.csv").exists()
    assert len(list((tmp_path / "overlay").glob("*.png"))) == 3


def test_run_with_scale_fills_mm(tmp_path):
    files = sorted(config.LABELME_DIR.glob("*.json"))[:1]
    rows = measure.run(input_paths=files, fmt="labelme", out_dir=tmp_path,
                       image_dir=None, draw=False, scale=0.01)
    assert rows[0]["cwm_mm"] == round(rows[0]["cwm_px"] * 0.01, 3)
    assert rows[0]["ch_mm"] == round(rows[0]["ch_px"] * 0.01, 3)


def test_run_records_missing_crimp_border(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({
        "shapes": [{"label": config.STRANDS_LABEL, "points": [[0, 0], [1, 0], [1, 1]]}],
        "imageWidth": 10, "imageHeight": 10,
    }), encoding="utf-8")

    rows = measure.run(input_paths=[bad], fmt="labelme", out_dir=tmp_path,
                       image_dir=None, draw=False, scale=None)
    assert rows[0]["status"] == "missing_crimp_border"
    assert rows[0]["cwm_px"] == ""


def test_run_does_not_abort_on_bad_sample(tmp_path):
    good = sorted(config.LABELME_DIR.glob("*.json"))[0]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({
        "shapes": [{"label": config.STRANDS_LABEL, "points": [[0, 0], [1, 0], [1, 1]]}],
        "imageWidth": 10, "imageHeight": 10,
    }), encoding="utf-8")

    rows = measure.run(input_paths=[bad, good], fmt="labelme", out_dir=tmp_path,
                       image_dir=None, draw=False, scale=None)
    assert len(rows) == 2
    assert rows[0]["status"] == "missing_crimp_border"
    assert rows[1]["status"] == "ok"


def test_run_records_no_overlay_image(tmp_path):
    good = sorted(config.LABELME_DIR.glob("*.json"))[0]
    rows = measure.run(input_paths=[good], fmt="labelme", out_dir=tmp_path,
                       image_dir=tmp_path, draw=True, scale=None)
    # 测量成功但没有底图 -> 数值照常输出，status 记 no_overlay_image
    assert rows[0]["status"] == "no_overlay_image"
    assert rows[0]["cwm_px"] > 0


def test_csv_written_matches_rows(tmp_path):
    files = sorted(config.LABELME_DIR.glob("*.json"))[:2]
    rows = measure.run(input_paths=files, fmt="labelme", out_dir=tmp_path,
                       image_dir=None, draw=False, scale=None)
    with (tmp_path / "result.csv").open(encoding="utf-8-sig", newline="") as f:
        written = list(csv.DictReader(f))
    assert len(written) == len(rows)
    assert written[0]["sample"] == rows[0]["sample"]
```

- [x] **步骤 2：运行测试验证失败**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_measure.py -v`
预期：FAIL，`ModuleNotFoundError: No module named 'measure'`

- [x] **步骤 3：写最少实现代码**

`measure.py`：

```python
# -*- coding: utf-8 -*-
"""主流程：加载标注 -> 计算 CH/CWM -> 写 CSV 和核对图。

命令行用法：
    python measure.py                              # 跑 config 里的默认目录
    python measure.py --fmt yolo                   # 用 YOLO txt 输入
    python measure.py --scale 0.0042               # 额外输出毫米
    python measure.py --no-overlay                 # 不画核对图
"""
import argparse
import sys
from pathlib import Path

import config
import geometry
import loader
import overlay
import report

OVERLAY_DIRNAME = "overlay"
CSV_NAME = "result.csv"


def _blank_row(name, status):
    return {"sample": name, "cwm_px": "", "ch_px": "", "cwm_mm": "", "ch_mm": "",
            "angle_deg": "", "fill_ratio": "", "n_points": "", "status": status}


def _ok_row(sample, result, scale, status="ok"):
    row = {
        "sample": sample.name,
        "cwm_px": round(result.cwm, 2),
        "ch_px": round(result.ch, 2),
        "cwm_mm": "",
        "ch_mm": "",
        "angle_deg": round(result.angle_deg, 2),
        "fill_ratio": round(result.fill_ratio, 4),
        "n_points": result.n_points,
        "status": status,
    }
    if scale:
        # 从已经取整的像素值换算，保证 cwm_mm == round(cwm_px * scale, 3) 恒成立
        row["cwm_mm"] = round(row["cwm_px"] * scale, 3)
        row["ch_mm"] = round(row["ch_px"] * scale, 3)
    return row


def process_one(path, fmt, image_dir, labelme_dir, default_size, draw,
                out_dir, scale):
    """处理一个标注文件，返回一行结果。任何单样本失败都转成 status，不抛异常。"""
    name = Path(path).stem
    try:
        if fmt == "labelme":
            sample = loader.load_labelme(path, image_dir=image_dir)
        else:
            sample = loader.load_yolo_txt(path, image_dir=image_dir,
                                          labelme_dir=labelme_dir,
                                          image_size=default_size)
    except loader.SampleError as exc:
        return _blank_row(name, exc.status)

    try:
        result = geometry.measure_ch_cwm(sample.points)
    except geometry.GeometryError as exc:
        return _blank_row(name, exc.status)

    status = "ok"
    if draw:
        if sample.image_path is None:
            status = "no_overlay_image"
        else:
            out_png = Path(out_dir) / OVERLAY_DIRNAME / (sample.name + ".png")
            overlay.draw_overlay(sample.image_path, result, out_png,
                                 label=sample.name)

    return _ok_row(sample, result, scale, status=status)


def run(input_paths, fmt, out_dir, image_dir=None, labelme_dir=None,
        default_size=None, draw=True, scale=None):
    """处理一批标注文件，写 CSV，返回结果行列表。"""
    rows = []
    for path in input_paths:
        rows.append(process_one(path, fmt, image_dir, labelme_dir,
                                default_size, draw, out_dir, scale))

    report.write_csv(rows, Path(out_dir) / CSV_NAME)
    return rows


def collect_inputs(input_dir, fmt):
    pattern = "*.json" if fmt == "labelme" else "*.txt"
    return sorted(Path(input_dir).glob(pattern))


def main(argv=None):
    parser = argparse.ArgumentParser(description="压接端子 CH/CWM 批处理")
    parser.add_argument("--input", default=None,
                        help="标注目录，默认用 config 里的设置")
    parser.add_argument("--fmt", choices=["labelme", "yolo"], default="labelme",
                        help="输入格式：labelme JSON 或 YOLO-seg txt")
    parser.add_argument("--out", default=None, help="输出目录")
    parser.add_argument("--scale", type=float, default=None,
                        help="像素转毫米系数（mm/px），不填则只输出像素")
    parser.add_argument("--no-overlay", action="store_true",
                        help="不生成核对图，只出 CSV")
    args = parser.parse_args(argv)

    if args.input:
        input_dir = Path(args.input)
    else:
        input_dir = config.LABELME_DIR if args.fmt == "labelme" else config.LABELS_DIR

    out_dir = Path(args.out) if args.out else config.OUT_DIR
    # yolo txt 没有图像尺寸，靠同名 labelme JSON 补齐
    labelme_dir = config.LABELME_DIR if args.fmt == "yolo" else None

    paths = collect_inputs(input_dir, args.fmt)
    if not paths:
        print("在 %s 里没找到 %s 文件，退出。" % (input_dir, args.fmt), file=sys.stderr)
        return 1

    scale = args.scale if args.scale is not None else config.DEFAULT_SCALE

    rows = run(input_paths=paths, fmt=args.fmt, out_dir=out_dir,
               image_dir=config.IMAGE_DIR, labelme_dir=labelme_dir,
               draw=not args.no_overlay, scale=scale)

    ok = sum(1 for r in rows if r["status"] in ("ok", "no_overlay_image"))
    print("处理 %d 个样本，成功 %d 个。" % (len(rows), ok))
    for r in rows:
        if r["status"] not in ("ok", "no_overlay_image"):
            print("  失败：%s -> %s" % (r["sample"], r["status"]))
    print("CSV: %s" % (out_dir / CSV_NAME))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [x] **步骤 4：运行测试验证通过**

运行：`cd /e/yolo/crimp_measure && python -m pytest tests/test_measure.py -v`
预期：6 passed

- [x] **步骤 5：跑全部测试确认没有回归**

运行：`cd /e/yolo/crimp_measure && python -m pytest -v`
预期：全部 passed（geometry 17 + loader 9 + report 5 + overlay 4 + measure 6 = 41）

- [x] **步骤 6：Commit**

```bash
cd /e/yolo/crimp_measure
git add measure.py tests/test_measure.py
git commit -m "feat: 主流程与命令行入口"
```

---

### 任务 9：全量跑真实数据并核对

**文件：**
- 修改：`E:\yolo\crimp_measure\README.md`（新建，写用法）

这是验证任务，不写新测试。

- [x] **步骤 1：全量跑 66 个样本**

```bash
cd /e/yolo/crimp_measure
python measure.py
```

预期输出：`处理 66 个样本，成功 66 个。`，且没有「失败」行。

- [x] **步骤 2：核对 CSV 的统计量**

```bash
cd /e/yolo/crimp_measure
python -c "
import csv, statistics as st
rows = list(csv.DictReader(open('out/result.csv', encoding='utf-8-sig')))
assert len(rows) == 66, len(rows)
bad = [r for r in rows if r['status'] != 'ok']
print('非 ok 行:', [(r['sample'], r['status']) for r in bad])
cw = [float(r['cwm_px']) for r in rows]
ch = [float(r['ch_px']) for r in rows]
fr = [float(r['fill_ratio']) for r in rows]
print('CWM 中位 %.1f  范围 %.1f~%.1f' % (st.median(cw), min(cw), max(cw)))
print('CH 中位 %.1f  范围 %.1f~%.1f' % (st.median(ch), min(ch), max(ch)))
print('fill_ratio 中位 %.3f  范围 %.3f~%.3f' % (st.median(fr), min(fr), max(fr)))
print('CWM>CH 的行数 %d/66' % sum(1 for r in rows if float(r['cwm_px']) > float(r['ch_px'])))
"
```

预期：
- 非 ok 行为空（每张图都有 crimp border 和底图）
- CWM 中位 ≈ 340.8，CH 中位 ≈ 223.8
- CWM 范围 ≈ 302~507，CH 范围 ≈ 200~330
- `CWM > CH` 的行数 = 66/66
- `fill_ratio` 全部 ≥ 1.0

若中位数与上述偏差超过 1%，说明几何实现有问题，先回头查，不要继续。

> 注：初版这里写的 CH 范围是「212~348」，那是**轴对齐口径**的数字——按 `docs/design.md` 记录的 +6.2%
> 中位膨胀回算正好对上（199.8×1.062≈212、329.6×1.06≈348）。最小外接矩形口径下实测为 200~330，
> 已按实测修正。为排除口径误用的可能，另用**密集角度扫描**（0.01° 步长暴力搜索最小面积矩形）
> 独立复核全部 66 个样本，与旋转卡壳结果最大偏差 CWM 0.0061 px、CH 0.0116 px。

- [x] **步骤 3：人工抽查核对图**

随机挑 3 张打开看：`out/overlay/` 下的 PNG。检查
- 青色矩形四边贴住压接件轮廓
- 品红 CWM 线跨越最宽方向，绿色 CH 线跨越最窄方向
- 两条线互相垂直
- 左上角数值和 CSV 里同一 `sample` 的行一致

- [x] **步骤 4：写 `README.md`**

```markdown
# 压接端子 CH/CWM 批处理工具

从压接截面标注计算压接高度 CH 和可测量压接宽度 CWM。

## 口径

取 `crimp border` 轮廓凸包的**最小面积外接矩形**：长边 = CWM，短边 = CH。
该口径对样品摆放角度不敏感，适合批量处理。

这里的 **CWM 是可测量压接宽度**（Measurable Crimp Width），量的是导体压接处**最外边缘**之间的距离。
它和标准里的 **CW 压接宽度**不是同一个量——CW 量的是左右两个**卷曲半径圆**切点之间的距离，
而卷曲半径是压接钳口的参数（标准原文称之为 tool-dependent），从标注掩膜上无法稳定提取。
详见 `docs/design.md` 第三节。

## 安装

    pip install -r requirements.txt

## 用法

    python measure.py                              # 跑默认目录（config.py 里配置）
    python measure.py --fmt yolo                   # 改用 YOLO txt 输入
    python measure.py --scale 0.0042               # 额外输出毫米列
    python measure.py --no-overlay                 # 只出 CSV，不画核对图
    python measure.py --input D:\other\labelme --out D:\other\out

## 输出

    out/result.csv              每行一个样本，utf-8-sig 编码，Excel 可直接打开
    out/overlay/<样本名>.png     核对图，叠加外接矩形和 CH/CWM 测量线

## CSV 列

| 列 | 含义 |
|---|---|
| sample | 样本名 |
| cwm_px / ch_px | 可测量压接宽度 / 压接高度（像素） |
| cwm_mm / ch_mm | 毫米值，未提供 `--scale` 时留空 |
| angle_deg | 外接矩形长边倾角 |
| fill_ratio | 矩形面积 ÷ 凸包面积，恒 ≥ 1；同批内明显偏离的样本值得回看 |
| n_points | 轮廓顶点数 |
| status | ok / no_overlay_image / missing_crimp_border / too_few_points / degenerate_hull / missing_image_size |

## 换数据要改什么

改 `config.py` 里的 `DATA_DIR`、`DEFAULT_IMAGE_SIZE`。若新批次的图像尺寸与旧批不同，
务必同步更新 `DEFAULT_IMAGE_SIZE`，否则 YOLO txt 输入的像素换算会错。

## 测试

    python -m pytest -v
```

- [x] **步骤 5：Commit**

```bash
cd /e/yolo/crimp_measure
git add README.md
git commit -m "docs: 补充使用说明"
```

---

## 完成标准

- [x] `python -m pytest -v` 全绿（41 个用例）
- [x] `python measure.py` 跑完 66 个样本，0 个失败
- [x] `out/result.csv` 中位 CWM ≈ 340.8、CH ≈ 223.8
- [x] 抽查核对图，矩形贴合轮廓、两条测量线互相垂直
- [x] 换一批新标注，只需改 `config.py` 后重跑即可

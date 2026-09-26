# -*- coding: utf-8 -*-
"""工作台后端 · 单图管线: 推理 → 测量 → 画线 → PNG。

数据流:
    上传图片 bytes
      → run_detection(model, img_bytes, imgsz): ultralytics 推理, 返回 objs
      → pick_contours(objs): 同类取面积最大, 得到 outer/inner 点集
      → measure_full.measure_all(outer, inner): Ch/Cw/αw/La
      → measure_run.draw_one(...): 画轮廓+测量线, 落临时 PNG
      → analyze_file(...): 组装 {status, sample, image, measures, time_cost}
  编辑后重测(无推理):
      → remeasure(outer, inner, file_bytes, filename): 同上但跳过 run_detection,
        detect_s 恒 0.0, 与 analyze_file 返回同构

模型由 app.py 在启动时加载一次(YOLO(models/best.onnx), ONNX Runtime CPU 后端),
作为参数传入本模块 —— 本模块不自己加载模型, 方便测试注入 FakeModel。

注意: 下方 sys.path.insert 是进程级副作用 —— crimp_measure / supporting_angle/src
没有 __init__.py(受"不改动现有代码"约束), 只能临时把目录挂进 sys.path; 它影响
同进程内后续所有 import 的解析, 未来维护者勿删(删则导入失败), 重构时需保留
等价的路径注入。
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

    measure_all 内部的 calculate_aw 只接受点集、不接受 inner=None, 故这条分支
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


def _measure_draw(outer, inner, file_bytes, filename):
    """测量 + 画图共享尾部: 返回 (image_data_uri, measures, measure_s)。
    无内轮廓走 _measures_without_inner; 坏轮廓抛 geometry.GeometryError,
    由调用方转 geometry_error 状态。"""
    t1 = time.perf_counter()
    measures = (measure_all(outer, inner) if inner is not None
                else _measures_without_inner(outer))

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
    return _image_data_uri(png_bytes), measures, time.perf_counter() - t1


def analyze_file(model, file_bytes, filename, imgsz, conf=CONF):
    """一条龙: 推理 → 测量 → 画线 → 组装结果 dict。

    返回:
        {
          'status': 'ok' | 'partial' | 'no_detection' | 'geometry_error',
          'sample': 文件名去扩展名,
          'image':  data URI(PNG 结果图; no_detection / geometry_error 时为原图),
          'measures': [{name, value, unit, line, pass}, ...] 或 [],
          'time_cost': {'detect_s': float, 'measure_s': float},
          'error':   str(仅 geometry_error 有),
          'outer'/'inner': 检出轮廓点列表(前端编辑用; 无时为 None)
        }
    领域级失败一律转成 status, 不向调用方抛异常。
    """
    t0 = time.perf_counter()
    objs = run_detection(model, file_bytes, imgsz, conf=conf)
    detect_s = time.perf_counter() - t0

    outer, inner = pick_contours(objs)
    if outer is None:
        return {'status': 'no_detection', 'sample': Path(filename).stem,
                'image': _image_data_uri(file_bytes), 'measures': [],
                'time_cost': {'detect_s': round(detect_s, 2), 'measure_s': 0.0},
                'error': None, 'outer': None, 'inner': None}

    try:
        image_uri, measures, measure_s = _measure_draw(outer, inner,
                                                       file_bytes, filename)
    except geometry.GeometryError as exc:
        return {'status': 'geometry_error', 'sample': Path(filename).stem,
                'image': _image_data_uri(file_bytes), 'measures': [],
                'time_cost': {'detect_s': round(detect_s, 2), 'measure_s': 0.0},
                'error': exc.status, 'outer': None, 'inner': None}

    status = 'partial' if inner is None else 'ok'
    return {'status': status, 'sample': Path(filename).stem,
            'image': image_uri,
            'measures': _measures_json(measures),
            'time_cost': {'detect_s': round(detect_s, 2),
                          'measure_s': round(measure_s, 2)},
            'error': None,
            'outer': outer.tolist(),
            'inner': inner.tolist() if inner is not None else None}


def remeasure(outer, inner, file_bytes, filename):
    """编辑后重测: 纯几何+画图, 无推理。返回与 analyze_file 同构的 dict
    (time_cost.detect_s 恒 0.0), 前端复用同一响应形状做实时刷新。

    outer/inner: (N,2) np.ndarray; inner 可为 None(仅外轮廓可编辑)。
    """
    try:
        image_uri, measures, measure_s = _measure_draw(outer, inner,
                                                       file_bytes, filename)
    except geometry.GeometryError as exc:
        return {'status': 'geometry_error', 'sample': Path(filename).stem,
                'image': _image_data_uri(file_bytes), 'measures': [],
                'time_cost': {'detect_s': 0.0, 'measure_s': 0.0},
                'error': exc.status, 'outer': None, 'inner': None}

    status = 'partial' if inner is None else 'ok'
    return {'status': status, 'sample': Path(filename).stem,
            'image': image_uri,
            'measures': _measures_json(measures),
            'time_cost': {'detect_s': 0.0, 'measure_s': round(measure_s, 2)},
            'error': None,
            'outer': outer.tolist(),
            'inner': inner.tolist() if inner is not None else None}

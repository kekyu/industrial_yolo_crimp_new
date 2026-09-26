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

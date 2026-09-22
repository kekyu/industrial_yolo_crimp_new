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

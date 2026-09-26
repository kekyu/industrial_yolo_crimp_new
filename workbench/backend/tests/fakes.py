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

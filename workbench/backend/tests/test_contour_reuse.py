# -*- coding: utf-8 -*-
"""同图复用已编辑轮廓的测试：图片指纹入库 → 再上传跳过 YOLO 直接重测。

用户场景：上传图 → 改轮廓 → 保存到批次 → 再传同一张图，
第二次出来的轮廓和数值必须是编辑后的样子，而不是 YOLO 初始轮廓。
"""
import hashlib
import io
import json

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import app
from fakes import FakeModel, FakeResult

client = TestClient(app.app)


def _jpg(size=(200, 120)):
    buf = io.BytesIO()
    Image.new("RGB", size, (40, 40, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def _rect(w, h, dx=0, dy=0):
    return [[dx, dy], [dx + w, dy], [dx + w, dy + h], [dx, dy + h]]


# 一组"人工编辑过"的轮廓（外框 + 内框）
_EDITED_OUTER = _rect(100, 40, 10, 10)
_EDITED_INNER = _rect(50, 20, 35, 20)


class _ExplodingModel:
    """复用命中时 YOLO 根本不该被调用——被调了就直接炸。"""
    def predict(self, source=None, conf=None, imgsz=None):
        raise AssertionError("复用轮廓时不应重新跑 YOLO 推理")


def _seed_edited(db, image_hash, batch_name="复用过的批次"):
    """模拟"改完轮廓已保存到批次"：/api/ingest 带 hash + 轮廓点集。"""
    app.app.state.store = db
    r = client.post("/api/ingest", json={
        "sample": "edited-one", "batch_name": batch_name,
        "measures": [{"name": "Ch", "value": 1.0, "unit": "mm"}],
        "status": "ok",
        "outer": _EDITED_OUTER, "inner": _EDITED_INNER,
        "file_path": "", "image_hash": image_hash})
    assert r.status_code == 200, r.text
    return r.json()["batch_id"]


def test_store_finds_edited_by_hash(tmp_path):
    db = app.store.Store(tmp_path / "t.db")
    bid = _seed_edited(db, "hash-abc")
    hit = db.find_edited_sample_by_hash("hash-abc")
    assert hit is not None
    assert hit["outer"] == _EDITED_OUTER and hit["inner"] == _EDITED_INNER
    assert hit["batch_name"] == "复用过的批次" and hit["batch_id"] == bid
    assert db.find_edited_sample_by_hash("nonexistent") is None
    db.close()


def test_empty_hash_never_clears_existing(tmp_path):
    """老入口（CSV）不传 hash：空串不能把已存的指纹覆盖掉。"""
    db = app.store.Store(tmp_path / "t.db")
    bid = _seed_edited(db, "hash-keep")
    # 同批次同名样本再 upsert 一次但不带 hash（模拟重导 CSV）
    sid = db.upsert_sample(bid, "edited-one", image_path="x.jpg")
    assert db.get_sample(sid)["image_hash"] == "hash-keep"
    db.close()


def test_analyze_reuses_edited_contour_without_yolo(tmp_path):
    db = app.store.Store(tmp_path / "t.db")
    img = _jpg()
    image_hash = hashlib.sha256(img).hexdigest()
    _seed_edited(db, image_hash)

    app.app.state.model = _ExplodingModel()   # 若没复用会抛 AssertionError
    try:
        r = client.post("/api/analyze",
                        files={"file": ("same.jpg", img, "image/jpeg")})
        assert r.status_code == 200, r.text
        body = r.json()
    finally:
        delattr(app.app.state, "model")

    assert body["image_hash"] == image_hash
    assert body["reused"] == {"from_batch": "复用过的批次", "sample": "edited-one"}
    # 出来的轮廓就是库存里编辑过的那组（逐点比对）
    assert np.allclose(np.array(body["outer"]), np.array(_EDITED_OUTER))
    assert np.allclose(np.array(body["inner"]), np.array(_EDITED_INNER))
    assert body["measures"]                  # 复用后同样重算出数值


def test_analyze_falls_back_to_yolo_for_new_image(tmp_path):
    """指纹没命中（新图）→ 正常走 YOLO，reused 为 None。"""
    db = app.store.Store(tmp_path / "t.db")
    _seed_edited(db, "some-other-hash")
    app.app.state.model = FakeModel(FakeResult(
        [np.array(_rect(100, 40, 10, 10)), np.array(_rect(50, 20, 35, 20))],
        [1, 0], [0.9, 0.8]))
    try:
        r = client.post("/api/analyze",
                        files={"file": ("new.jpg", _jpg(), "image/jpeg")})
        assert r.status_code == 200
        body = r.json()
    finally:
        delattr(app.app.state, "model")
    assert body["reused"] is None
    assert len(body["image_hash"]) == 64     # sha256 hex


def test_remeasure_returns_image_hash(tmp_path):
    """编辑后重测也要回传指纹，前端保存批次时才能带上它。"""
    r = client.post("/api/remeasure", data={
        "outer": json.dumps(_EDITED_OUTER),
        "inner": json.dumps(_EDITED_INNER)},
        files={"file": ("x.jpg", _jpg(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["image_hash"] == hashlib.sha256(_jpg()).hexdigest()
    assert body["reused"] is None


def test_latest_edit_wins_for_same_hash(tmp_path):
    """同一张图被多个批次保存过：最新编辑的那条生效。"""
    db = app.store.Store(tmp_path / "t.db")
    h = "hash-dup"
    _seed_edited(db, h, batch_name="旧批次")
    app.app.state.store = db
    r = client.post("/api/ingest", json={
        "sample": "edited-two", "batch_name": "新批次",
        "measures": [{"name": "Ch", "value": 2.0, "unit": "mm"}],
        "outer": _rect(90, 30, 5, 5), "inner": None,
        "image_hash": h})
    assert r.status_code == 200
    hit = db.find_edited_sample_by_hash(h)
    assert hit["batch_name"] == "新批次"
    assert hit["outer"] == _rect(90, 30, 5, 5)
    db.close()

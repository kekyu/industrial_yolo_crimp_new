# -*- coding: utf-8 -*-
"""人工确认闭环测试：detection_records 表 / 入库端点 / 历史列表 / 图片回读。

红线固化：algorithm_result 由服务端按限值重判，客户端伪造的 pass 不能洗白；
human_result 只接受 ok/ng（工业现场语言，不叫 true/false）；图片只存路径。
"""
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app

client = TestClient(app.app)


def _jpg(size=(64, 48)):
    buf = io.BytesIO()
    Image.new("RGB", size, (40, 40, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def _store(tmp_path):
    db = app.store.Store(tmp_path / "t.db")
    app.app.state.store = db
    return db


# ---------------- store 层 ----------------

def test_add_and_get_record(tmp_path):
    db = _store(tmp_path)
    rid = db.add_detection_record(
        article="HSD-0.64", batch_id=None,
        measures=[{"name": "Ch", "value": 0.853, "unit": "mm"},
                  {"name": "αw", "value": None, "unit": "deg"}],
        algorithm_result="ng",
        ai_opinion='{"local": {"verdict": "agree"}}', human_result="ng")
    rec = db.get_detection_record(rid)
    assert rec["article"] == "HSD-0.64" and rec["human_result"] == "ng"
    assert rec["ch"] == "0.853" and rec["aw"] == ""      # None → 空串, 保真在 json
    assert json.loads(rec["measures_json"])[0]["name"] == "Ch"
    assert json.loads(rec["ai_opinion"])["local"]["verdict"] == "agree"
    db.close()


def test_add_record_rejects_bad_human_result(tmp_path):
    db = _store(tmp_path)
    with pytest.raises(ValueError):
        db.add_detection_record(article="", batch_id=None, measures=[],
                                algorithm_result="ok", ai_opinion="",
                                human_result="true")     # 现场叫 ok/ng, 不叫 true/false
    db.close()


def test_list_records_mismatch_flag(tmp_path):
    db = _store(tmp_path)
    db.add_detection_record(article="", batch_id=None,
                            measures=[{"name": "Ch", "value": 1.0, "unit": "mm"}],
                            algorithm_result="ng", ai_opinion="", human_result="ok")
    db.add_detection_record(article="", batch_id=None,
                            measures=[{"name": "Ch", "value": 1.0, "unit": "mm"}],
                            algorithm_result="unknown", ai_opinion="", human_result="ok")
    recs = db.list_detection_records()
    assert [r["id"] for r in recs] == [2, 1]             # 新确认的在前
    assert recs[1]["mismatch"] is True                   # 算法 ng vs 人工 ok
    assert recs[0]["mismatch"] is False                  # 算法 unknown 不算误判
    assert "image_path" not in recs[0]                   # 本机绝对路径不下发
    assert recs[0]["has_image"] is False
    db.close()


def test_image_path_roundtrip(tmp_path):
    db = _store(tmp_path)
    rid = db.add_detection_record(article="", batch_id=None, measures=[],
                                  algorithm_result="ok", ai_opinion="",
                                  human_result="ok")
    p = db.images_dir / ("%d.jpg" % rid)
    p.write_bytes(_jpg())
    db.set_detection_image(rid, str(p))
    assert db.get_detection_record(rid)["image_path"] == str(p)
    assert db.images_dir.parent == db.path.parent        # 图片目录跟库文件同级
    db.close()


# ---------------- HTTP 端点 ----------------

def test_create_record_happy_path(tmp_path):
    db = _store(tmp_path)
    rows = [{"name": "αw", "value": 10.0, "unit": "deg"},
            {"name": "Ch", "value": 2.0, "unit": "mm"}]
    r = client.post("/api/detection-records",
                    data={"measures": json.dumps(rows), "article": "",
                          "human_result": "ok",
                          "ai_opinion": json.dumps({"local": {"verdict": "agree"}})},
                    files={"file": ("x.jpg", _jpg(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["human_result"] == "ok"
    # αw 10° 过(硬规则), Ch 是 mm 对 px 全局限值 unknown → 有 pass 无 fail → ok
    assert body["algorithm_result"] == "ok"
    rec = db.get_detection_record(body["id"])
    assert rec["image_path"].endswith("%d.jpg" % body["id"])
    assert Path(rec["image_path"]).is_file()             # 图片真的落盘了
    db.close()


def test_create_record_server_rejudges(tmp_path):
    """客户端全报 pass 也洗不白：αw=35° 触发硬规则 → 算法 ng；人工改 ok 记 mismatch。"""
    db = _store(tmp_path)
    rows = [{"name": "αw", "value": 35.0, "unit": "deg", "pass": "pass"}]
    r = client.post("/api/detection-records",
                    data={"measures": json.dumps(rows), "human_result": "ok"},
                    files={"file": ("x.jpg", _jpg(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["algorithm_result"] == "ng"              # 服务端重判, 不信客户端
    assert db.list_detection_records()[0]["mismatch"] is True
    db.close()


def test_create_record_rejects_bad_inputs(tmp_path):
    _store(tmp_path)
    rows = json.dumps([{"name": "Ch", "value": 2.0, "unit": "mm"}])
    # human_result 只接受 ok/ng
    r = client.post("/api/detection-records",
                    data={"measures": rows, "human_result": "true"},
                    files={"file": ("x.jpg", _jpg(), "image/jpeg")})
    assert r.status_code == 400
    # measures 必须是非空 JSON 数组
    r = client.post("/api/detection-records",
                    data={"measures": "not-json", "human_result": "ok"},
                    files={"file": ("x.jpg", _jpg(), "image/jpeg")})
    assert r.status_code == 400
    # ai_opinion 仅留档, 但必须是合法 JSON, 库里不混垃圾
    r = client.post("/api/detection-records",
                    data={"measures": rows, "human_result": "ok",
                          "ai_opinion": "not-json"},
                    files={"file": ("x.jpg", _jpg(), "image/jpeg")})
    assert r.status_code == 400


def test_list_and_image_endpoints(tmp_path):
    db = _store(tmp_path)
    rows = [{"name": "αw", "value": 10.0, "unit": "deg"}]
    r = client.post("/api/detection-records",
                    data={"measures": json.dumps(rows), "human_result": "ng",
                          "ai_opinion": json.dumps({"local": {"verdict": "agree"}})},
                    files={"file": ("x.jpg", _jpg(), "image/jpeg")})
    rid = r.json()["id"]
    r = client.get("/api/detection-records")
    assert r.status_code == 200
    body = r.json()
    rec = next(x for x in body["records"] if x["id"] == rid)
    assert rec["human_result"] == "ng" and rec["has_image"] is True
    # 统计: 总数 1, NG 1, OK 0; αw10° 算法 ok 但人工 ng → 1 条不一致
    assert body["stats"] == {"total": 1, "ok": 0, "ng": 1, "mismatch": 1}
    # 详情: measures 与 AI 意见原样回读
    d = client.get("/api/detection-records/%d" % rid).json()
    assert d["measures"][0]["value"] == 10.0
    assert d["ai_opinion_obj"]["local"]["verdict"] == "agree"
    assert d["has_image"] is True
    r = client.get("/api/detection-records/%d/image" % rid)
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"    # JPEG 头
    assert client.get("/api/detection-records/99999").status_code == 404
    assert client.get("/api/detection-records/99999/image").status_code == 404
    db.close()


def test_stats_count_ok_ng_mismatch(tmp_path):
    db = _store(tmp_path)
    # αw 10° → 算法 ok；人工 ng → mismatch
    client.post("/api/detection-records",
                data={"measures": json.dumps([{"name": "αw", "value": 10.0,
                                               "unit": "deg"}]),
                      "human_result": "ng"},
                files={"file": ("a.jpg", _jpg(), "image/jpeg")})
    # αw 35° → 算法 ng；人工 ng → 一致
    client.post("/api/detection-records",
                data={"measures": json.dumps([{"name": "αw", "value": 35.0,
                                               "unit": "deg"}]),
                      "human_result": "ng"},
                files={"file": ("b.jpg", _jpg(), "image/jpeg")})
    stats = client.get("/api/detection-records").json()["stats"]
    assert stats == {"total": 2, "ok": 0, "ng": 2, "mismatch": 1}
    db.close()

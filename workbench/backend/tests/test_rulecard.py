# -*- coding: utf-8 -*-
"""Rule Card 全链路测试：校验/转换/落盘/Qwen 提取(mock)/API 端点/批次按型号选限值。"""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app
from workbench.backend.ai import rulecard
from workbench.backend.agent import store as store_mod

client = TestClient(app.app)

# 与 TextAPI/rule_cards/HSD-0.64.json 同源的卡片夹具
HSD_CARD = {
    "article": "HSD-0.64",
    "rules": {
        "BaseThickness": {"value": "0.20", "unit": "mm"},
        "Ch": {"min": 1.90, "max": 2.10, "unit": "mm"},
        "Cw": {"min": 3.00, "max": 3.40, "unit": "mm"},
        "La": {"min": 0.35, "max": 0.45, "unit": "mm"},
        "alphaW": {"max": 30, "unit": "deg"},
    },
}


# ---------- 校验与规范化 ----------

def test_validate_card_normalizes_numbers():
    card = rulecard.validate_card(HSD_CARD)
    assert card["article"] == "HSD-0.64"
    assert card["rules"]["BaseThickness"]["value"] == 0.2   # "0.20" → float
    assert card["rules"]["alphaW"]["max"] == 30.0


def test_validate_card_rejects_missing_article():
    bad = {"article": None, "rules": {"Ch": {"min": 1.0, "max": 2.0}}}
    with pytest.raises(rulecard.RulecardError) as ei:
        rulecard.validate_card(bad)
    assert ei.value.reason == "no_article"


def test_validate_card_rejects_empty_rules():
    with pytest.raises(rulecard.RulecardError) as ei:
        rulecard.validate_card({"article": "X", "rules": {"Ch": {}}})
    assert ei.value.reason == "bad_schema"


# ---------- 卡 → 限值 ----------

def test_card_to_limits_hsd_mapping():
    limits = rulecard.card_to_limits(rulecard.validate_card(HSD_CARD))
    assert limits["schema"] == "crimp.limits/1"
    assert limits["unit"] == "mm" and limits["article"] == "HSD-0.64"
    assert limits["default"]["CH"] == {"lower": 1.9, "upper": 2.1, "unit": "mm"}
    assert limits["default"]["CWM"] == {"lower": 3.0, "upper": 3.4, "unit": "mm"}
    assert limits["default"]["LA"] == {"lower": 0.35, "upper": 0.45, "unit": "mm"}
    assert limits["default"]["AW"] == {"upper": 30.0, "unit": "deg"}
    assert "CH" in limits["default"] and "Ch" not in limits["default"]
    # BaseThickness 不进限值表, 而是标定锚点元数据
    assert limits["base_thickness_mm"] == 0.2
    assert "BaseThickness" not in limits["default"]


def test_card_to_limits_single_bound_only():
    """只有 max 的指标不写 lower（apply_limits 不会把缺字段当 0）。"""
    limits = rulecard.card_to_limits(rulecard.validate_card(
        {"article": "X", "rules": {"alphaW": {"max": 30, "unit": "deg"}}}))
    assert limits["default"]["AW"] == {"upper": 30.0, "unit": "deg"}


# ---------- 落盘 ----------

def test_save_card_writes_card_and_limits(tmp_path):
    saved = rulecard.save_card(HSD_CARD, card_dir=tmp_path / "cards",
                               limits_dir=tmp_path / "limits")
    assert saved["article"] == "HSD-0.64"
    card = json.loads((tmp_path / "cards" / "HSD-0.64.json").read_text(encoding="utf-8"))
    assert card["rules"]["Ch"]["min"] == 1.9
    limits = json.loads(
        (tmp_path / "limits" / "limits_HSD-0.64.json").read_text(encoding="utf-8"))
    assert limits["default"]["CH"]["lower"] == 1.9


def test_sanitize_article_blocks_path_tricks():
    assert rulecard.sanitize_article('a/b\\c:d*e?f"g<h>i|j') == "a-b-c-d-e-f-g-h-i-j"
    assert rulecard.sanitize_article("  HSD-0.64  ") == "HSD-0.64"
    assert rulecard.sanitize_article("") == ""


def test_limits_file_for_missing_article(tmp_path, monkeypatch):
    monkeypatch.setattr(rulecard, "LIMITS_DIR", tmp_path)
    assert rulecard.limits_file_for("") is None
    assert rulecard.limits_file_for("NOPE-9.9") is None
    # 存在时返回路径
    f = tmp_path / "limits_X.json"
    f.write_text("{}", encoding="utf-8")
    assert rulecard.limits_file_for("X") == f


# ---------- Qwen 提取（注入假 chat_fn, 不出网） ----------

def _fake_chat(content):
    def chat_fn(messages, **kwargs):
        assert messages[0]["content"][0]["type"] == "text"      # 提示词在
        assert messages[0]["content"][1]["type"] == "image_url"  # 图在
        return content
    return chat_fn


def test_extract_rulecard_parses_fenced_json():
    raw = "```json\n" + json.dumps(HSD_CARD) + "\n```"
    card = rulecard.extract_rulecard("data:image/png;base64,xxx",
                                     chat_fn=_fake_chat(raw), api_key="k")
    assert card["article"] == "HSD-0.64"


def test_extract_rulecard_strips_think_block():
    raw = "<think>let me see {not json}</think>" + json.dumps(HSD_CARD)
    card = rulecard.extract_rulecard("data:image/png;base64,xxx",
                                     chat_fn=_fake_chat(raw), api_key="k")
    assert card["article"] == "HSD-0.64"


def test_extract_rulecard_article_override_wins():
    card = rulecard.extract_rulecard("data:image/png;base64,xxx",
                                     article_override="MY-01",
                                     chat_fn=_fake_chat(json.dumps(HSD_CARD)),
                                     api_key="k")
    assert card["article"] == "MY-01"


def test_extract_rulecard_no_key_raises():
    with pytest.raises(rulecard.RulecardError) as ei:
        rulecard.extract_rulecard("data:image/png;base64,xxx", api_key="")
    assert ei.value.reason == "no_api_key"


# ---------- API 端点 ----------

@pytest.fixture
def _tmp_rulecard_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(rulecard, "CARD_DIR", tmp_path / "cards")
    monkeypatch.setattr(rulecard, "LIMITS_DIR", tmp_path / "limits")
    return tmp_path


def _png_bytes():
    from io import BytesIO
    from PIL import Image
    buf = BytesIO()
    Image.new("RGB", (80, 60), (250, 250, 250)).save(buf, format="PNG")
    return buf.getvalue()


def test_api_upload_rulecard_ok(_tmp_rulecard_dirs, monkeypatch):
    monkeypatch.setattr(rulecard, "extract_rulecard",
                        lambda data_uri, article_override="", **kw: dict(HSD_CARD))
    r = client.post("/api/rulecard",
                    files={"file": ("spec.png", _png_bytes(), "image/png")},
                    data={"article": ""})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["article"] == "HSD-0.64"
    assert body["limits"]["default"]["CH"]["lower"] == 1.9
    # 落盘两份文件
    cards = client.get("/api/rulecards").json()["cards"]
    assert cards[0]["article"] == "HSD-0.64" and cards[0]["limits_ready"] is True


def test_api_upload_rulecard_503_no_key(_tmp_rulecard_dirs, monkeypatch):
    from workbench.backend.ai import ai_config
    monkeypatch.setattr(ai_config, "QWEN_API_KEY", "")
    r = client.post("/api/rulecard",
                    files={"file": ("spec.png", _png_bytes(), "image/png")})
    assert r.status_code == 503


def test_api_upload_rulecard_400_no_article(_tmp_rulecard_dirs, monkeypatch):
    monkeypatch.setattr(rulecard, "extract_rulecard",
                        lambda data_uri, article_override="", **kw:
                            {"article": None, "rules": {}})
    r = client.post("/api/rulecard",
                    files={"file": ("spec.png", _png_bytes(), "image/png")})
    assert r.status_code == 400
    assert "规格书识别失败" in r.json()["detail"]


# ---------- 批次按型号选限值 ----------

def test_batch_with_article_persists_and_uses_article_limits(tmp_path):
    """article 非空跑批 → 批次行写 article; 入库判定用该型号限值文件。"""
    import time
    from io import BytesIO
    from PIL import Image
    from fakes import FakeModel, FakeResult

    def rect(w, h, dx=0, dy=0):
        import numpy as np
        return np.array([[dx, dy], [dx + w, dy], [dx + w, dy + h], [dx, dy + h]],
                        dtype=float)

    buf = BytesIO()
    Image.new("RGB", (200, 120), (40, 40, 40)).save(buf, format="JPEG")
    (tmp_path / "a.jpg").write_bytes(buf.getvalue())

    db = store_mod.Store(tmp_path / "t.db")     # 注入 tmp 库, 避免污染真实 crimp.db
    app.app.state.store = db
    app.app.state.model = FakeModel(FakeResult(
        [rect(100, 40, 10, 10), rect(50, 20, 35, 20)], [1, 0], [0.9, 0.8]))
    r = client.post("/api/batch", json={"folder": str(tmp_path),
                                        "article": "HSD-0.64"})
    assert r.status_code == 200
    bid = r.json()["batch_id"]
    assert r.json()["article"] == "HSD-0.64"
    deadline = time.time() + 10
    while True:
        s = client.get("/api/batch/" + bid).json()
        if s["finished"]:
            break
        assert time.time() < deadline
        time.sleep(0.05)
    assert s["article"] == "HSD-0.64"
    # 跑批完成后不自动入库, 需像前端一样点"保存批次"才写 db
    sv = client.post("/api/batch/" + bid + "/save",
                     json={"batch_name": "test-hsd-article"})
    assert sv.status_code == 200, sv.text
    s = client.get("/api/batch/" + bid).json()
    # db 批次行记下 article
    assert db.get_batch(s["db_batch_id"])["article"] == "HSD-0.64"
    db.close()


def test_store_batch_article_roundtrip(tmp_path):
    db = store_mod.Store(tmp_path / "t.db")
    bid = db.upsert_batch(name="b1", article="HSD-0.64")
    assert db.get_batch(bid)["article"] == "HSD-0.64"
    # 空串不清空已有值
    db.upsert_batch(name="b1", article="")
    assert db.get_batch(bid)["article"] == "HSD-0.64"
    # 可更新为别的型号
    db.upsert_batch(name="b1", article="OTHER")
    assert db.get_batch(bid)["article"] == "OTHER"
    db.close()


# ---------- 卡片基材厚度 → BT 标定锚点（尾巴1）----------

def test_analyze_file_uses_card_base_thickness():
    """analyze_file(base_thickness_mm=0.25): 同一夹具 BT=10px →
    mm_per_pixel=0.025、Ch=1.0mm、Bt 恒 0.25，标定信息回传 base_mm=0.25。"""
    import numpy as np
    from fakes import FakeModel, FakeResult

    outer = np.array([[10, 10], [110, 10], [110, 50], [10, 50]], dtype=float)
    inner = np.array([[35, 20], [85, 20], [85, 40], [35, 40]], dtype=float)

    def jpg():
        from io import BytesIO
        from PIL import Image
        buf = BytesIO()
        Image.new("RGB", (200, 120), (40, 40, 40)).save(buf, format="JPEG")
        return buf.getvalue()

    import engine
    res = engine.analyze_file(FakeModel(FakeResult([outer, inner], [1, 0],
                                                   [0.9, 0.8])),
                              jpg(), "x.jpg", 640, base_thickness_mm=0.25)
    got = {m["name"]: m for m in res["measures"]}
    assert got["Bt"]["value"] == 0.25 and got["Bt"]["bt_px"] == 10.0
    assert got["Bt"]["mm_per_pixel"] == 0.025
    assert got["Ch"]["value"] == 1.0           # 40px × 0.025
    assert got["Cw"]["value"] == 2.5           # 100px × 0.025
    assert res["calibration"] == {"bt_px": 10.0, "mm_per_pixel": 0.025,
                                  "base_mm": 0.25}
    # 不传时仍是默认 0.20
    res0 = engine.analyze_file(FakeModel(FakeResult([outer, inner], [1, 0],
                                                    [0.9, 0.8])),
                               jpg(), "x.jpg", 640)
    assert res0["calibration"]["base_mm"] == 0.2
    assert {m["name"]: m for m in res0["measures"]}["Ch"]["value"] == 0.8


def test_batch_uses_card_base_thickness(tmp_path, monkeypatch):
    """跑批 article 的限值文件带 base_thickness_mm=0.25 →
    worker 读出并传给每张图, CSV 与标定按 0.25 走。"""
    import time
    import json as _json
    from io import BytesIO
    from PIL import Image
    from fakes import FakeModel, FakeResult

    # 该型号的限值文件放临时目录(含非默认基材厚度)
    limits_dir = tmp_path / "ai"
    limits_dir.mkdir()
    (limits_dir / "limits_BT-TEST.json").write_text(_json.dumps({
        "schema": "crimp.limits/1", "unit": "mm", "article": "BT-TEST",
        "default": {}, "base_thickness_mm": 0.25}), encoding="utf-8")
    monkeypatch.setattr(rulecard, "LIMITS_DIR", limits_dir)

    def rect(w, h, dx=0, dy=0):
        import numpy as np
        return np.array([[dx, dy], [dx + w, dy], [dx + w, dy + h], [dx, dy + h]],
                        dtype=float)

    buf = BytesIO()
    Image.new("RGB", (200, 120), (40, 40, 40)).save(buf, format="JPEG")
    (tmp_path / "a.jpg").write_bytes(buf.getvalue())

    db = store_mod.Store(tmp_path / "t.db")
    app.app.state.store = db
    app.app.state.model = FakeModel(FakeResult(
        [rect(100, 40, 10, 10), rect(50, 20, 35, 20)], [1, 0], [0.9, 0.8]))
    r = client.post("/api/batch", json={"folder": str(tmp_path),
                                        "article": "BT-TEST"})
    assert r.status_code == 200
    bid = r.json()["batch_id"]
    deadline = time.time() + 10
    while True:
        s = client.get("/api/batch/" + bid).json()
        if s["finished"]:
            break
        assert time.time() < deadline
        time.sleep(0.05)
    csv_path = next(Path(s["output_dir"]).glob("*_measure.csv"))
    lines = csv_path.read_text(encoding="utf-8-sig").strip().splitlines()
    # sample,ch,cw,aw,la,bt,bt_px,mm_per_pixel,status
    assert lines[1] == "a,1.0,2.5,,,0.25,10.0,0.025,ok"
    db.close()

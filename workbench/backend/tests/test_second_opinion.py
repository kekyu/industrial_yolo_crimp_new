# -*- coding: utf-8 -*-
"""B4 VLM 复核二诊测试：本地规则意见 / 脱敏图 / VLM 解析与开关 / API 编排。

红线在测试里固化：二诊接口只返回意见，不回写 pass；客户端传来的 pass 被丢弃。
"""
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app
from fakes import FakeModel, FakeResult
from workbench.backend.ai import ai_config, metrics, second_opinion

client = TestClient(app.app)


# ---------------- 构造判定样本的小工具 ----------------

def _judge(rows, limits, status="ok"):
    """工作台 measures 行 → apply_limits 后的 (sample, info)。"""
    sample = metrics.from_measures(rows, "_", status=status)
    info = metrics.apply_limits([sample], limits, metrics.unit_of([sample]))
    return sample, info


_MM_LIMITS = {
    "schema": "crimp.limits/1", "unit": "mm",
    "default": {"CH": {"lower": 1.9, "upper": 2.1},
                "CWM": {"lower": 3.0, "upper": 3.4},
                "LA": {"lower": 0.35, "upper": 0.45}},
}


# ---------------- 本地规则复核 ----------------

def test_local_agrees_with_aw_hard_rule_fail():
    # Ch 给宽松限值避免贴线/单位错配干扰，本用例只验证 AW 硬规则
    limits = {"schema": "crimp.limits/1", "unit": "mm",
              "default": {"CH": {"lower": 1.5, "upper": 2.5}}}
    rows = [{"name": "Ch", "value": 2.0, "unit": "mm"},
            {"name": "αw", "value": 31.2, "unit": "deg"}]
    sample, info = _judge(rows, limits)
    opinion = second_opinion.local_opinion(sample, info, limits)
    assert opinion["source"] == "local"
    assert opinion["verdict"] == "agree"        # 认同系统的不合格判定
    fails = [r for r in opinion["regions"] if r["level"] == "fail"]
    assert len(fails) == 1 and fails[0]["metric"] == "AW"
    assert "30" in fails[0]["reason"] and "31.2" in fails[0]["reason"]
    assert opinion["suggestions"]               # 必须有可执行建议


def test_local_upper_limit_fail_text():
    rows = [{"name": "Ch", "value": 2.18, "unit": "mm"}]
    sample, info = _judge(rows, _MM_LIMITS)
    opinion = second_opinion.local_opinion(sample, info, _MM_LIMITS)
    region = next(r for r in opinion["regions"] if r["level"] == "fail")
    assert region["metric"] == "CH"
    assert "上限 2.1" in region["reason"] and "2.18" in region["reason"]


def test_local_borderline_is_doubt():
    """合格但距上限 2.4% → watch，verdict=存疑。"""
    rows = [{"name": "Ch", "value": 2.05, "unit": "mm"}]
    sample, info = _judge(rows, _MM_LIMITS)
    opinion = second_opinion.local_opinion(sample, info, _MM_LIMITS)
    watch = [r for r in opinion["regions"] if r["level"] == "watch"]
    assert len(watch) == 1 and watch[0]["metric"] == "CH"
    assert opinion["verdict"] == "doubt"
    assert any("抽检" in s for s in opinion["suggestions"])


def test_local_clean_pass_agrees_no_regions():
    limits = {"schema": "crimp.limits/1", "unit": "mm",
              "default": {"CH": {"lower": 1.5, "upper": 2.5}}}
    rows = [{"name": "Ch", "value": 2.0, "unit": "mm"}]
    sample, info = _judge(rows, limits)
    opinion = second_opinion.local_opinion(sample, info, limits)
    assert opinion["verdict"] == "agree"
    assert opinion["regions"] == []


def test_local_partial_status_missing_inner():
    rows = [{"name": "Ch", "value": 2.0, "unit": "px"}]
    sample, info = _judge(rows, None, status="ok_no_strands")
    opinion = second_opinion.local_opinion(sample, info, None,
                                           status="ok_no_strands")
    assert opinion["verdict"] == "doubt"
    assert any(r["level"] == "missing" and "内轮廓" in r["reason"]
               for r in opinion["regions"])


def test_local_unit_mismatch_flagged():
    """限值 mm、本图 px → applied=False/unit_mismatch → missing 区域。"""
    rows = [{"name": "Ch", "value": 400.0, "unit": "px"}]
    sample, info = _judge(rows, _MM_LIMITS)
    assert info["applied"] is False and info["reason"] == "unit_mismatch"
    opinion = second_opinion.local_opinion(sample, info, _MM_LIMITS)
    assert any(r["level"] == "missing" and "单位" in r["reason"]
               for r in opinion["regions"])


# ---------------- VLM 回包解析 ----------------

def test_parse_vlm_ok():
    out = second_opinion.parse_vlm(json.dumps({
        "verdict": "doubt",
        "regions": [{"metric": "Ch", "reason": "测量线疑似偏移"}],
        "suggestions": ["建议复测一张", "检查钳口"]}, ensure_ascii=False))
    assert out["verdict"] == "doubt"
    assert out["regions"][0]["label"].startswith("Ch")
    assert len(out["suggestions"]) == 2


@pytest.mark.parametrize("bad", [
    {"verdict": "yes", "regions": [], "suggestions": ["a", "b"]},
    {"verdict": "agree", "regions": [{"metric": "XX", "reason": "x"}],
     "suggestions": ["a", "b"]},
    {"verdict": "agree", "regions": [], "suggestions": ["only-one"]},
    {"verdict": "agree", "regions": "x", "suggestions": ["a", "b"]},
])
def test_parse_vlm_rejects_bad(bad):
    from workbench.backend.ai import llm
    with pytest.raises(llm.LLMError):
        second_opinion.parse_vlm(json.dumps(bad, ensure_ascii=False))


# ---------------- 脱敏图 ----------------

def test_render_review_image_desensitized():
    big = Image.new("RGB", (2000, 1000), (30, 30, 30))
    buf_in = io.BytesIO()
    big.save(buf_in, format="JPEG")
    measures = [{"name": "Ch", "line": [[100, 100], [100, 900]]}]
    raw = second_opinion.render_review_image(
        buf_in.getvalue(), outer=[[50, 50], [1950, 50], [1950, 950], [50, 950]],
        inner=[[200, 200], [1800, 200], [1800, 800], [200, 800]],
        measures=measures)
    im = Image.open(io.BytesIO(raw))
    assert im.format == "JPEG" and max(im.size) <= second_opinion.MAX_SIDE
    assert not im.getexif()                  # EXIF 已随重编码剥离


# ---------------- vlm_opinion 开关与调用 ----------------

def test_vlm_disabled_by_default(monkeypatch):
    monkeypatch.setattr(ai_config, "VLM_SECOND_OPINION_ENABLED", False)
    with pytest.raises(second_opinion.SecondOpinionError) as exc:
        second_opinion.vlm_opinion(b"x", {}, {})
    assert exc.value.reason == "server_disabled"


def test_vlm_no_api_key(monkeypatch):
    monkeypatch.setattr(ai_config, "VLM_SECOND_OPINION_ENABLED", True)
    monkeypatch.setattr(ai_config, "QWEN_API_KEY", "")
    with pytest.raises(second_opinion.SecondOpinionError) as exc:
        second_opinion.vlm_opinion(b"x", {}, {})
    assert exc.value.reason == "no_api_key"


def test_vlm_opinion_with_mock_chat(monkeypatch):
    monkeypatch.setattr(ai_config, "VLM_SECOND_OPINION_ENABLED", True)
    monkeypatch.setattr(ai_config, "QWEN_API_KEY", "ms-test")

    def fake_chat(messages, base_url, api_key, model, timeout, use_proxy):
        # 多模态消息：一文本一图
        assert messages[0]["content"][1]["type"] == "image_url"
        return json.dumps({"verdict": "agree", "regions": [],
                           "suggestions": ["图像与数值一致", "按正常流程流转"]},
                          ensure_ascii=False)

    sample, info = _judge([{"name": "Ch", "value": 2.0, "unit": "mm"}],
                          _MM_LIMITS)
    out = second_opinion.vlm_opinion(b"jpegbytes", sample, info,
                                     limits=_MM_LIMITS, chat_fn=fake_chat)
    assert out["verdict"] == "agree" and out["source"] == "vlm"
    assert out["model"]


def test_build_facts_has_no_sample_name():
    sample = metrics.from_measures(
        [{"name": "Ch", "value": 2.0, "unit": "mm"}], "机密样本号TOPSECRET")
    info = metrics.apply_limits([sample], _MM_LIMITS, "mm")
    facts = second_opinion.build_facts(sample, info, _MM_LIMITS)
    assert "TOPSECRET" not in json.dumps(facts, ensure_ascii=False)
    ch = next(m for m in facts["metrics"] if m["metric"] == "Ch")
    assert ch["limit_lower"] == 1.9 and ch["limit_upper"] == 2.1


# ---------------- HTTP 端点 ----------------

@pytest.fixture(autouse=True)
def _reset_model():
    yield
    if hasattr(app.app.state, "model"):
        delattr(app.app.state, "model")


def _jpg(size=(200, 120)):
    buf = io.BytesIO()
    Image.new("RGB", size, (40, 40, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def test_features_default_off(monkeypatch):
    # 本机 local.env 可能开着 VLM; 该用例验证的是"默认关闭"行为, 需自行钉住开关
    monkeypatch.setattr(ai_config, "VLM_SECOND_OPINION_ENABLED", False)
    assert client.get("/api/features").json()["vlm_second_opinion"] is False


def test_second_opinion_400_bad_measures():
    r = client.post("/api/second-opinion", data={"measures": "not-json"})
    assert r.status_code == 400


def test_second_opinion_local_only():
    rows = [{"name": "Ch", "value": 2.18, "unit": "mm"}]
    r = client.post("/api/second-opinion",
                    data={"measures": json.dumps(rows), "article": "HSD-0.64"})
    assert r.status_code == 200
    body = r.json()
    assert body["vlm"] is None and body["vlm_error"] is None
    assert body["local"]["verdict"] == "agree"
    assert any(x["metric"] == "CH" for x in body["local"]["regions"])


def test_second_opinion_ignores_client_pass():
    """客户端伪造 pass=pass 也不能洗白超标值：服务端重判仍是 fail 区域。"""
    rows = [{"name": "Ch", "value": 2.18, "unit": "mm", "pass": "pass"}]
    body = client.post("/api/second-opinion",
                       data={"measures": json.dumps(rows),
                             "article": "HSD-0.64"}).json()
    assert any(r["level"] == "fail" for r in body["local"]["regions"])


def test_second_opinion_vlm_disabled_server_side(monkeypatch):
    monkeypatch.setattr(ai_config, "VLM_SECOND_OPINION_ENABLED", False)
    rows = [{"name": "Ch", "value": 2.0, "unit": "mm"}]
    r = client.post(
        "/api/second-opinion",
        data={"measures": json.dumps(rows), "use_vlm": "1"},
        files={"file": ("x.jpg", _jpg(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["vlm"] is None
    assert body["vlm_error"]["reason"] == "server_disabled"
    assert body["local"]                      # 本地意见不受影响


def test_second_opinion_vlm_enabled_orchestration(monkeypatch):
    monkeypatch.setattr(ai_config, "VLM_SECOND_OPINION_ENABLED", True)
    monkeypatch.setattr(second_opinion, "vlm_opinion",
                        lambda *a, **k: {"source": "vlm", "verdict": "doubt",
                                         "regions": [], "suggestions": ["s1", "s2"],
                                         "model": "fake-vl"})
    rows = [{"name": "Ch", "value": 2.0, "unit": "mm",
             "line": [[0, 0], [0, 10]]},
            {"name": "αw", "value": 1.2, "unit": "deg", "line": None}]
    r = client.post(
        "/api/second-opinion",
        data={"measures": json.dumps(rows), "use_vlm": "true",
              "outer": json.dumps([[0, 0], [10, 0], [10, 10]])},
        files={"file": ("x.jpg", _jpg(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["vlm"]["verdict"] == "doubt" and body["vlm_error"] is None
    assert body["local"]


def test_analyze_attaches_server_judgment():
    """/api/analyze 响应里 measures 带服务端判的 pass；mm 样本对 px 全局限值
    → 单位错配，长度项保持 unknown（只有 αw 硬规则会出 pass/fail）。"""
    import numpy as np

    def rect(w, h, dx=0, dy=0):
        return np.array([[dx, dy], [dx + w, dy], [dx + w, dy + h], [dx, dy + h]],
                        dtype=float)

    app.app.state.model = FakeModel(FakeResult(
        [rect(100, 40, 10, 10), rect(50, 20, 35, 20)], [1, 0], [0.9, 0.8]))
    r = client.post("/api/analyze", data={"imgsz": "640"},
                    files={"file": ("x.jpg", _jpg(), "image/jpeg")})
    body = r.json()
    assert body["status"] == "ok"
    assert "judgment" in body
    ch = next(m for m in body["measures"] if m["name"] == "Ch")
    assert ch["pass"] == "unknown"            # mm 值 vs px 限值 → 不判
    aw = next(m for m in body["measures"] if m["name"] == "αw")
    # 合成矩形无 V 槽 → αw 无值，不参与判定，保持 None（不是 pass）
    assert aw.get("pass") is None


def test_ingest_drops_client_pass(tmp_path):
    """/api/ingest 不信客户端 pass：传 fail 进来，库里存 unknown。"""
    db = app.store.Store(tmp_path / "t.db")
    app.app.state.store = db
    r = client.post("/api/ingest", json={
        "sample": "s1", "batch_name": "b1",
        "measures": [{"name": "Ch", "value": 2.18, "unit": "mm",
                      "pass": "fail"}]})
    assert r.status_code == 200
    bid = r.json()["batch_id"]
    s = db.find_sample(bid, "s1")
    ch = next(m for m in s["metrics"] if m["name"] == "CH")
    assert ch["pass"] == "unknown"
    db.close()

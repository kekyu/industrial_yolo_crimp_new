# -*- coding: utf-8 -*-
"""B4 · VLM 复核二诊（第二意见）。

红线（产品需求，不可破）：
    AI（无论本地规则还是外部视觉模型）**只能给建议**，不回写、不修改任何
    Pass/Fail；最终判定由人工做出。本模块的产物里没有 pass 字段写回路径，
    app 层也只把它原样转给前端展示。

两道复核，先后有序：
    1. 本地规则复核 local_opinion（默认、永远执行、不联网）：
       解释是哪条规则判的不合格、偏差多少；并给出"存疑"启发项
       （贴线 5% 以内 / 未检出内轮廓 / 未完成毫米标定）。
    2. 外部视觉模型 vlm_opinion（默认关闭，手动开启）：
       把**脱敏后的图片**（只画轮廓和测量线、无文字无文件名、剥 EXIF、
       限长边）+ 测量事实发给 Qwen 视觉模型，回 "同意/存疑 + 关注区域 + 建议"。

外部 API 有两层开关，缺一不可：服务端 local.env 的 CRIMP_VLM_SECOND_OPINION=1
（默认关），以及前端用户当次手动打开的开关（默认关）。
"""
import io
import json

from PIL import Image, ImageDraw

from workbench.backend.ai import ai_config as config
from workbench.backend.ai import llm
from workbench.backend.ai import metrics
from workbench.backend.ai.rulecard import strip_think

# 库内指标名 → 给人 / 给 VLM 看的名字
DISPLAY = {"CH": "Ch 压接高度", "CWM": "Cw 可测压接宽度",
           "AW": "αw 支撑角", "LA": "La 支撑间距", "BT": "Bt 基材厚度"}
# VLM 回包 metric 字段允许的取值（工作台叫法）
VLM_METRICS = {"Ch", "Cw", "αw", "La", "Bt", "overall"}

# 贴线启发：合格但距上限/下限 5% 以内 → 存疑，建议人工关注
BORDER_RATIO = 0.05
MAX_SIDE = 1280          # 脱敏图最长边（隐私 + 控制视觉 token）
JPEG_QUALITY = 85

# 脱敏图配色（与 measure_run.draw_one 同色系，但本图不含任何文字）
_C_OUTER = (0, 180, 0)
_C_INNER = (42, 42, 165)
_C_LINE = {"Ch": (255, 170, 0), "Cw": (255, 0, 255),
           "αw": (255, 0, 0), "La": (255, 0, 0), "Bt": (255, 255, 255)}
_C_CASE = (0, 0, 0)

AGREE, DOUBT = "agree", "doubt"


class SecondOpinionError(RuntimeError):
    """reason 机器可读（server_disabled/no_api_key/bad_json/no_image …）。"""

    def __init__(self, reason, detail=""):
        self.reason = reason
        self.detail = detail
        super().__init__("%s: %s" % (reason, detail) if detail else reason)


# ---------------- 本地规则复核（默认、不联网） ----------------

def _fail_region(metric):
    """一条不合格指标 → 关注区域（数值逐位取自判定结果，不经任何模型润色）。"""
    name = metric["name"]
    label = DISPLAY.get(name, name)
    value, unit = metric.get("value"), metric.get("unit", "")
    limit, dev, kind = metric.get("limit"), metric.get("dev"), metric.get("kind")
    if metric.get("rule") == metrics.AW_RULE:
        reason = ("%s 超过内置硬规则上限 %s°：实测 %s°，超出 %s°"
                  % (label, limit, value, round(abs(float(dev)), 2)))
    elif kind == "upper":
        reason = ("%s 超出上限：实测 %s%s，上限 %s%s，超出 %s%s"
                  % (label, value, unit, limit, unit,
                     round(abs(float(dev)), 2), unit))
    else:
        reason = ("%s 低于下限：实测 %s%s，下限 %s%s，偏低 %s%s"
                  % (label, value, unit, limit, unit,
                     round(abs(float(dev)), 2), unit))
    return {"metric": name, "label": label, "level": "fail", "reason": reason}


def _borderline_regions(sample, limits):
    """合格但贴线（距任一可用限值 5% 以内）→ watch 区域。
    αw 用硬规则的 30°；无限值文件或单位错配时不做长度项贴线判断。"""
    watch = []
    blocks = (limits or {}).get("default") or {}
    for metric in sample["metrics"]:
        if metric.get("pass") != metrics.PASS:
            continue
        name, value = metric["name"], metric.get("value")
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        bounds = []
        if name == "AW":
            bounds = [metrics.AW_MAX_DEG]
        block = blocks.get(name) if isinstance(blocks, dict) else None
        if isinstance(block, dict):
            bounds = [b for b in (block.get("lower"), block.get("upper"))
                      if b is not None]
        for bound in bounds:
            try:
                bound = float(bound)
            except (TypeError, ValueError):
                continue
            if bound and abs(value - bound) <= abs(bound) * BORDER_RATIO:
                label = DISPLAY.get(name, name)
                watch.append({
                    "metric": name, "label": label, "level": "watch",
                    "reason": "%s 实测 %s%s，距规格限 %s%s 已不足 5%%，贴线需人工关注"
                              % (label, metric.get("value"), metric.get("unit", ""),
                                 bound, metric.get("unit", ""))})
                break
    return watch


def _fail_suggestion(name):
    if name == "AW":
        return ["检查截面制样的装夹角度是否偏斜",
                "核对压接对中与钳口状态，调机后做首件复检"]
    if name in ("CH", "CWM", "LA"):
        return ["复测该试样确认数值是否复现",
                "检查压接压力设置与钳口磨损，按超差方向调整工艺参数"]
    return ["复测该试样确认数值是否复现"]


def local_opinion(sample, info, limits, status="ok"):
    """本地规则复核（确定性，无模型）。

    sample: metrics.from_measures 产出并已 apply_limits 的统一样本
    info:   apply_limits 返回的判定口径
    返回 {source, verdict, summary, regions, suggestions}；不含任何写回通道。
    """
    regions, suggestions = [], []
    fails = [m for m in sample["metrics"] if m.get("pass") == metrics.FAIL]
    for m in fails:
        regions.append(_fail_region(m))
        for text in _fail_suggestion(m["name"]):
            if text not in suggestions:
                suggestions.append(text)

    for region in _borderline_regions(sample, limits if info.get("applied") else None):
        regions.append(region)
    if any(r["level"] == "watch" for r in regions) and \
            "该指标贴近规格限，建议加密抽检并复测" not in suggestions:
        suggestions.append("该指标贴近规格限，建议加密抽检并复测")

    # 完整性问题（存疑，不算不合格但要提醒人工）
    if status in ("partial", "ok_no_strands"):
        regions.append({"metric": "overall", "label": "内轮廓缺失",
                        "level": "missing",
                        "reason": "未检出铜丝内轮廓，αw/La/Bt 无法测量，长度项未完成毫米标定"})
        suggestions.append("建议重新制样或提高 imgsz 重检，补全内轮廓后再判定")
    if not info.get("applied") and not info.get("limits_unit"):
        regions.append({"metric": "overall", "label": "未配置规格限值",
                        "level": "missing",
                        "reason": "没有该型号的限值文件，长度项未参与判定（仅 αw 硬规则生效）"})
    elif info.get("reason") == "unit_mismatch":
        regions.append({"metric": "overall", "label": "单位错配",
                        "level": "missing",
                        "reason": "本图长度项为 %s，限值单位为 %s，长度项未参与判定"
                                  % (info.get("unit"), info.get("limits_unit"))})
        suggestions.append("建议更换可识别基材厚度的画面重测，拿到毫米结果后再按规格判定")

    has_fail = any(r["level"] == "fail" for r in regions)
    has_watch = any(r["level"] in ("watch", "missing") for r in regions)
    if has_watch:
        verdict = DOUBT
        summary = ("本地规则复核：存疑——有 %d 个贴线/缺失项建议人工关注%s"
                   % (sum(1 for r in regions if r["level"] != "fail"),
                      "，另有 %d 项超标" % len(fails) if fails else ""))
    elif has_fail:
        verdict = AGREE
        summary = "本地规则复核：认同不合格判定，%d 项超标" % len(fails)
    else:
        verdict = AGREE
        summary = "本地规则复核：认同系统判定，未发现异常"
        suggestions = ["测量与规则判定一致，可按正常流程流转",
                       "建议按批次抽检计划继续抽查"]

    return {"source": "local", "verdict": verdict, "summary": summary,
            "regions": regions, "suggestions": suggestions[:4]}


# ---------------- 脱敏图片 ----------------

def render_review_image(image_bytes, outer=None, inner=None, measures=None,
                        max_side=MAX_SIDE):
    """原图 → 脱敏复核图 JPEG bytes。

    脱敏动作：
      - 在原图上重画外/内轮廓与测量线（颜色与结果图一致），**不写任何文字、
        不带样本名/文件名**；
      - 重新解码/编码，EXIF 等元数据自然丢弃；
      - 最长边压到 max_side，降低外传数据量。
    measures: 引擎 measures 行（line 为像素坐标点对）。
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img)

    def poly(points, color, width=2):
        pts = [(float(x), float(y)) for x, y in points]
        if len(pts) >= 2:
            draw.line(pts + [pts[0]], fill=color, width=width)

    def line(seg, color):
        if not seg or len(seg) != 2:
            return
        p0, p1 = tuple(seg[0]), tuple(seg[1])
        draw.line([p0, p1], fill=_C_CASE, width=7)
        draw.line([p0, p1], fill=color, width=3)

    if outer:
        poly(outer, _C_OUTER)
    if inner:
        poly(inner, _C_INNER)
    for m in measures or []:
        seg = m.get("line")
        color = _C_LINE.get(m.get("name"))
        if seg is not None and color is not None:
            line(seg, color)

    w, h = img.size
    longest = max(w, h)
    if longest > max_side:
        ratio = max_side / float(longest)
        img = img.resize((max(1, round(w * ratio)), max(1, round(h * ratio))),
                         Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)   # JPEG 重编码不带 EXIF
    return buf.getvalue()


# ---------------- 外部视觉模型复核（默认关闭） ----------------

VLM_PROMPT = """你是汽车线束压接端子截面的视觉复核专家，现在提供"第二意见"。

你将收到两样东西：
1. 一张压接截面图：上面画了外轮廓（绿线）、内轮廓（棕线）以及测量线
   （Ch 橙、Cw 紫、αw/La 红、Bt 白）。图上没有任何文字和标识。
2. 本次测量事实 JSON：实测值、单位、限值区间、系统的本地判定。

硬性红线：
- 你只能提供参考意见，**绝对不能修改或宣布 Pass/Fail**，最终判定由人工做出。
- 只能基于图片和事实 JSON 发言，不要编造图片里没有的缺陷或数字。
- 重点核对：轮廓是否贴合真实截面、测量线位置与数值是否自洽、
  是否有制样缺陷（裂缝/偏斜/崩边）、指标虽合格但明显贴线。

请严格只输出一个 JSON 对象，不要输出任何解释文字：

{
  "verdict": "agree",
  "regions": [
    {"metric": "Ch", "reason": "一句话说明关注原因"}
  ],
  "suggestions": ["给操作员的可执行建议一", "可执行建议二"]
}

字段要求：
- verdict：agree = 图像与数值自洽、你认同系统判定；doubt = 有可疑点需要人工复核。
- metric 只能取 Ch / Cw / αw / La / Bt / overall；regions 最多 5 项，没有可疑点就给空数组。
- suggestions：2 到 4 条，每条不超过 100 个字，必须可执行。
- 不要在 JSON 外输出任何内容。

测量事实：
%s
"""


def build_facts(sample, info, limits=None):
    """发给 VLM 的事实 JSON：只有数值和判定口径，刻意不含样本名/文件名。"""
    metrics_out = []
    blocks = (limits or {}).get("default") or {}
    for m in sample["metrics"]:
        db_name = m["name"]
        # 反查回工作台叫法（CH→Ch），让 VLM 的 metric 字段与图注术语一致
        wb = next((wb for wb, db in metrics.WB_NAME_MAP.items() if db == db_name),
                  db_name)
        block = blocks.get(db_name) if isinstance(blocks, dict) else None
        metrics_out.append({
            "metric": wb,
            "value": m.get("value"),
            "unit": m.get("unit"),
            "system_judgment": m.get("pass"),
            "limit_lower": (block or {}).get("lower"),
            "limit_upper": (block or {}).get("upper"),
            "by_rule": m.get("rule"),
        })
    return {"limits_applied": info.get("applied"),
            "limits_reason": info.get("reason"),
            "sample_status": sample.get("status"),
            "metrics": metrics_out,
            "note": "system_judgment 由本地规则计算，你无权修改它"}


def parse_vlm(content):
    """VLM 回包 → 规范化 {verdict, regions, suggestions}；不合规抛 LLMError。"""
    data = llm.loads_json(strip_think(content))
    if not isinstance(data, dict):
        raise llm.LLMError("not_object", type(data).__name__)
    verdict = data.get("verdict")
    if verdict not in (AGREE, DOUBT):
        raise llm.LLMError("bad_type", "verdict 必须是 agree 或 doubt")
    regions_raw = data.get("regions", [])
    if not isinstance(regions_raw, list) or len(regions_raw) > 5:
        raise llm.LLMError("bad_type", "regions 必须是 0~5 项的数组")
    regions = []
    for item in regions_raw:
        if not isinstance(item, dict):
            raise llm.LLMError("bad_type", "regions 每项必须是对象")
        metric = str(item.get("metric", "")).strip()
        reason = str(item.get("reason", "")).strip()
        if metric not in VLM_METRICS or not reason:
            raise llm.LLMError("bad_type", "region 的 metric/reason 无效")
        if len(reason) > 120:
            reason = reason[:120]
        regions.append({"metric": metric,
                        "label": next((DISPLAY[k] for k in DISPLAY
                                       if DISPLAY[k].startswith(metric)), metric),
                        "reason": reason})
    suggestions = data.get("suggestions", [])
    if (not isinstance(suggestions, list)
            or not 2 <= len(suggestions) <= 4):
        raise llm.LLMError("bad_type", "suggestions 必须是 2~4 条的数组")
    clean_sug = []
    for item in suggestions:
        text = str(item or "").strip()
        if not text:
            raise llm.LLMError("bad_type", "suggestions 不能有空串")
        clean_sug.append(text[:100])
    return {"source": "vlm", "verdict": verdict,
            "regions": regions, "suggestions": clean_sug}


def vlm_opinion(image_jpeg, sample, info, limits=None, model=None, timeout=None,
                chat_fn=None, use_proxy=False):
    """脱敏图 + 测量事实 → VLM 第二意见。

    两道开关的服务端这道在这里强制；网络/解析错误抛 SecondOpinionError 或
    llm.LLMError，由调用方兜住（本地意见不受影响，照样返回）。
    """
    if not config.VLM_SECOND_OPINION_ENABLED:
        raise SecondOpinionError(
            "server_disabled",
            "服务端未启用外部视觉二诊（需在 local.env 设置 "
            "CRIMP_VLM_SECOND_OPINION=1 并重启后端）")
    if not config.QWEN_API_KEY:
        raise SecondOpinionError("no_api_key", "未配置 CRIMP_QWEN_API_KEY")
    if not image_jpeg:
        raise SecondOpinionError("no_image", "缺少脱敏图片")

    facts = json.dumps(build_facts(sample, info, limits),
                       ensure_ascii=False, indent=2)
    data_uri = "data:image/jpeg;base64," + _b64(image_jpeg)
    messages = [{"role": "user", "content": [
        {"type": "text", "text": VLM_PROMPT % facts},
        {"type": "image_url", "image_url": {"url": data_uri}}]}]
    chat = chat_fn or llm.chat
    fixup = ""
    for attempt in (1, 2):
        content = chat(
            messages if attempt == 1 else
            messages + [{"role": "user", "content": fixup}],
            base_url=config.QWEN_BASE_URL, api_key=config.QWEN_API_KEY,
            model=model or config.VLM_MODEL,
            timeout=timeout or config.QWEN_TIMEOUT, use_proxy=use_proxy)
        try:
            opinion = parse_vlm(content)
        except llm.LLMError as exc:
            if attempt == 2 or exc.reason not in ("bad_json", "not_object",
                                                  "bad_type"):
                raise SecondOpinionError(exc.reason, exc.detail) from exc
            fixup = ("上一次回答格式不合规（%s：%s）。请只输出规定的 JSON 对象。"
                     % (exc.reason, exc.detail))
            continue
        opinion["model"] = model or config.VLM_MODEL
        return opinion
    raise SecondOpinionError("bad_json")


def _b64(raw):
    import base64
    return base64.b64encode(raw).decode("ascii")

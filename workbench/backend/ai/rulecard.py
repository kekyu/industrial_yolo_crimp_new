# -*- coding: utf-8 -*-
"""Rule Card 全链路（B3 → A3 的桥）：规格书图片 → Qwen 视觉 → Rule Card → 限值文件。

每个品一张卡：Qwen 从规格书图片提取的 JSON 原样存
``TextAPI/rule_cards/<型号>.json``（来源可溯源），同时生成判定链路
（metrics.apply_limits）认识的 crimp.limits/1 限值文件
``workbench/backend/ai/limits_<型号>.json``。代码里没有任何一个规格数值——
新增一个品 = 上传一张新的规格书图片，不改代码。

名称映射（Rule Card → 库内限值名，与 agent/metrics 的 db 命名一致）:
    Ch → CH, Cw → CWM, La → LA, alphaW → AW（单位 deg）
    BaseThickness 不进限值表 —— 它是 BT 物理标定的锚点，作为
    base_thickness_mm 元数据随文件携带，供后续让标定读卡片上的真实值。

min/max → lower/upper；缺哪边就不写哪边（apply_limits 不会把缺字段当 0）。
"""
import json
import re
from pathlib import Path

from workbench.backend.ai import ai_config as config
from workbench.backend.ai import llm

PROJECT = Path(__file__).resolve().parent.parent.parent.parent
CARD_DIR = PROJECT / "TextAPI" / "rule_cards"
LIMITS_DIR = config.AI_DIR

# Rule Card 指标名 → 库内限值名；None = 不进限值表（只作元数据携带）
NAME_MAP = {"Ch": "CH", "Cw": "CWM", "La": "LA", "alphaW": "AW",
            "BaseThickness": None}

LIMITS_SCHEMA = "crimp.limits/1"

# 与 TextAPI/test_qwen.py 已验证的提取提示词同源
EXTRACT_PROMPT = """你现在是汽车线束压接端子规格书的数据提取助手。

请分析这张规格书图片，重点识别规格表中的以下信息：

1. Article / 端子型号
2. Base Thickness / Material Thickness
3. Ch
4. Cw
5. La
6. αW / alphaW
7. 每个参数对应的单位
8. 每个参数对应的公差、最小值和最大值

如果规格书使用"目标值 ± 公差"的形式，例如：

2.00 ± 0.10 mm

请计算：

min = 1.90
max = 2.10

如果规格书直接给出：

< 30°

则表示：

max = 30

特别注意：
- 必须根据图片中的实际内容提取。
- 不要猜测图片中没有出现的数据。
- 如果某个参数没有找到，请填写 null。
- 保留原始单位。
- 注意小数点、±符号和角度符号。
- 请识别表格中参数名称和数值之间的对应关系。

最后请严格按照下面的 JSON 格式输出，不要输出额外解释：

{
    "article": null,
    "rules": {
        "BaseThickness": {
            "value": null,
            "unit": "mm"
        },
        "Ch": {
            "min": null,
            "max": null,
            "unit": "mm"
        },
        "Cw": {
            "min": null,
            "max": null,
            "unit": "mm"
        },
        "La": {
            "min": null,
            "max": null,
            "unit": "mm"
        },
        "alphaW": {
            "max": null,
            "unit": "deg"
        }
    }
}
"""

_FILENAME_BAD = '<>:"/\\|?*'


class RulecardError(RuntimeError):
    """reason 是机器可读原因码（no_api_key / bad_schema / no_article …），
    detail 给人看。与 llm.LLMError 同构，方便上层统一翻译。"""

    def __init__(self, reason, detail=""):
        self.reason = reason
        self.detail = detail
        super().__init__("%s: %s" % (reason, detail) if detail else reason)


def sanitize_article(text):
    """型号 → 安全文件名主干。空串返回空串。"""
    cleaned = "".join("-" if ch in _FILENAME_BAD or ord(ch) < 32 else ch
                      for ch in str(text or ""))
    cleaned = " ".join(cleaned.split())
    return cleaned[:80].strip().strip(".")


def _num(value):
    """卡片数值 → float；null/空/不可解析返回 None（不猜）。"""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def validate_card(card):
    """Qwen 回包 → 规范化卡片。缺型号/没有可判定区间抛 RulecardError。

    规范化动作：数值统一转 float（转不动的那条边界丢弃）；完全没有
    min/max/value 的指标剔除；rules 为空则报错。unknown 的指标名原样保留。
    """
    if not isinstance(card, dict):
        raise RulecardError("bad_schema", "顶层不是 JSON 对象")
    article = sanitize_article(card.get("article"))
    if not article:
        raise RulecardError("no_article", "规格书上识别不到型号(article)")
    rules = card.get("rules")
    if not isinstance(rules, dict) or not rules:
        raise RulecardError("bad_schema", "rules 不是对象或为空")

    clean = {}
    for name, block in rules.items():
        if not isinstance(block, dict):
            continue
        entry = {key: _num(block.get(key)) for key in ("min", "max", "value")}
        entry = {key: val for key, val in entry.items() if val is not None}
        unit = str(block.get("unit", "") or "").strip()
        if unit:
            entry["unit"] = unit
        if entry:
            clean[str(name)] = entry
    if not clean:
        raise RulecardError("bad_schema", "没有识别到任何数值（min/max/value 全空）")
    return {"article": article, "rules": clean}


def card_to_limits(card):
    """一张规范化的 Rule Card → crimp.limits/1 限值字典。"""
    article = str(card.get("article") or "").strip()
    default = {}
    base_thickness = None
    for name, block in (card.get("rules") or {}).items():
        target = NAME_MAP.get(name, name)     # 未登记的指标名原样透传
        unit = str(block.get("unit", "") or "").strip()
        if target is None:                    # BaseThickness → 标定锚点元数据
            value = _num(block.get("value"))
            if value is not None:
                base_thickness = {"value": value, "unit": unit or "mm"}
            continue
        entry = {}
        lower, upper = _num(block.get("min")), _num(block.get("max"))
        if lower is not None:
            entry["lower"] = lower
        if upper is not None:
            entry["upper"] = upper
        if entry:
            if unit:
                entry["unit"] = unit
            default[target] = entry
    if not default:
        raise RulecardError("bad_schema", "卡片里没有任何可判定的数值区间")

    limits = {
        "schema": LIMITS_SCHEMA,
        "unit": next(iter(default.values())).get("unit", "mm"),
        "article": article,
        "note": "由规格图识别的 Rule Card %s.json 生成（%s），来源可溯源。"
                % (article, article),
        "default": default,
    }
    if base_thickness is not None:
        limits["base_thickness_mm"] = base_thickness["value"]
    return limits


def card_path_for(article, card_dir=None):
    return Path(card_dir or CARD_DIR) / ("%s.json" % sanitize_article(article))


def limits_path_for(article, limits_dir=None):
    return Path(limits_dir or LIMITS_DIR) / ("limits_%s.json" % sanitize_article(article))


def limits_file_for(article):
    """该型号的限值文件；不存在或型号为空返回 None（调用方回退全局限值）。"""
    if not article:
        return None
    path = limits_path_for(article)
    return path if path.is_file() else None


def save_card(card, card_dir=None, limits_dir=None):
    """规范化卡片 → 落两份文件（卡 + 限值），返回摘要。已存在就覆盖。"""
    card = validate_card(card)
    article = card["article"]
    card_dir = Path(card_dir or CARD_DIR)
    limits_dir = Path(limits_dir or LIMITS_DIR)
    card_dir.mkdir(parents=True, exist_ok=True)
    limits_dir.mkdir(parents=True, exist_ok=True)

    card_path = card_path_for(article, card_dir)
    limits_path = limits_path_for(article, limits_dir)
    card_path.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    limits = card_to_limits(card)
    limits_path.write_text(json.dumps(limits, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    return {"article": article, "card_path": str(card_path),
            "limits_path": str(limits_path), "limits": limits}


def extract_rulecard(image_data_uri, article_override="", base_url=None,
                     api_key=None, model=None, timeout=None, chat_fn=None,
                     use_proxy=False):
    """规格书图片(data URI) → Qwen 视觉 → 规范化卡片。不落盘。

    article_override 非空时以调用方给的型号为准（识别不可靠时的人工兜底）。
    chat_fn 可注入（测试用），签名与 llm.chat 一致。
    """
    api_key = config.QWEN_API_KEY if api_key is None else api_key
    if not api_key:
        raise RulecardError("no_api_key",
                            "未配置 CRIMP_QWEN_API_KEY（workbench/backend/ai/local.env）")
    messages = [{"role": "user", "content": [
        {"type": "text", "text": EXTRACT_PROMPT},
        {"type": "image_url", "image_url": {"url": image_data_uri}}]}]
    content = (chat_fn or llm.chat)(
        messages,
        base_url=base_url or config.QWEN_BASE_URL,
        api_key=api_key,
        model=model or config.QWEN_MODEL,
        timeout=timeout or config.QWEN_TIMEOUT,
        use_proxy=use_proxy)
    try:
        card = llm.loads_json(strip_think(content))
    except llm.LLMError as exc:
        raise RulecardError(exc.reason, "模型回包无法解析成 JSON") from exc
    card = validate_card(card)
    override = sanitize_article(article_override)
    if override:
        card["article"] = override
    return card


def list_cards(card_dir=None):
    """已有卡片清单：[{article, card_path, limits_ready}]。"""
    card_dir = Path(card_dir or CARD_DIR)
    rows = []
    if card_dir.is_dir():
        for path in sorted(card_dir.glob("*.json")):
            article = path.stem
            rows.append({"article": article, "card_path": str(path),
                         "limits_ready": limits_path_for(article).is_file()})
    return rows


# 提取回包里可能混入的思考标签（部分 Qwen 版本会带 <think>…</think>）
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text):
    return _THINK_RE.sub("", str(text or "")).strip()

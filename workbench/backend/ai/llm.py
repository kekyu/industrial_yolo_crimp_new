# -*- coding: utf-8 -*-
"""大模型接口：提示词、OpenAI 兼容的 HTTP 调用、回包校验、重试。

用标准库 ``urllib.request``，不引入第三方包（本项目明确不加依赖）。

**模型只写不含数字的散文**（总体评述 / 成因分析 / 建议）。所有数字由
narrative 的模板拼好，模型碰不到它们。``parse_prose`` 就是这条规矩的把关人：
回包里出现数字，整份丢弃并重试一次；再犯就降级成纯模板报告。
这条约束是"接口层"，产物的最终把关在 guard（产物层）——两道都要有。
"""
import json
import urllib.error
import urllib.request

from workbench.backend.ai import ai_config as config
from workbench.backend.ai import guard

PROSE_FIELDS = ("总体评述", "成因分析", "建议")
# 可以靠"再说一遍"纠正的错误；传输类错误不在此列（401 重试多少次还是 401）
CORRECTABLE = ("bad_json", "not_object", "missing_field", "extra_field",
               "bad_type", "too_long", "digits_in_prose")
MAX_LEN = {"总体评述": 300, "成因分析": 600}
MAX_ADVICE_LEN = 400
ADVICE_MIN, ADVICE_MAX = 2, 5

SYSTEM_PROMPT = """你是压接端子质量分析助手。你只能基于用户给出的 JSON 事实做定性分析。

硬性规则（违反任意一条，本次回答都会被程序整份丢弃并重试）：
1. 你的回答里不得出现任何阿拉伯数字，包括全角数字、小数、百分号前的数字。
   也不要写「1.」「2.」「（1）」「①」这类编号，请用「其一」「其二」「再次」组织，
   或者只写分句。
2. 不要复述任何测量值、限值、偏差、百分比、试样数量、序号。
   报告里所有数字都由程序另行写入，你的文字只会被插在程序写好的句子之间。
3. 可以照抄样本名（一字不改，含其中的字符）；但不要自己改写、简写或补充样本名。
4. 不要编造 JSON 里没有的试样、原因、限值、结论或标准条款。
5. 不要输出 Markdown 标题、表格、代码块、链接。
6. 只输出一个 JSON 对象，前后不要有任何解释文字。

分析要求：
- 总体评述：一段话，概括本批的分布形态、一致性、是否存在系统性偏离。
- 成因分析：针对 JSON 里列出的未通过项，按「现象 → 可能的工艺成因」分析。
  可考虑的成因：压接钳口磨损或压力设定、端子来料批次差异、线径或绞合结构差异、
  截面制样与装夹角度、标注掩膜毛刺。判断不了就明确写「需要人工复核」。
- 建议：给出可执行的下一步动作（复检、调机、抽检、核对标注等），
  不要给出带数字的建议值。
"""

USER_TEMPLATE = """下面是本批的测量事实（JSON）。请按规定只输出一个 JSON 对象，字段恰好是这三个：

{"总体评述": "字符串", "成因分析": "字符串", "建议": ["字符串", "字符串"]}

建议给两到五条。再次提醒：整个回答里不得出现任何阿拉伯数字。

事实：
%s
"""

HINT = {
    "bad_json": "整份回答不是合法的 JSON 对象",
    "not_object": "顶层不是一个 JSON 对象",
    "missing_field": "缺少某个字段",
    "extra_field": "多出了字段",
    "bad_type": "字段类型或取值不对",
    "too_long": "某一段太长",
    "digits_in_prose": "出现了数字",
}


class LLMError(RuntimeError):
    """reason 是机器可读的原因码（no_api_key / timeout / digits_in_prose …）。

    reason 只会进 ai_report.json，不会进报告正文——因为 "http_500" 里
    带着数字，写进正文会污染数值校验。
    """

    def __init__(self, reason, detail=""):
        self.reason = reason
        self.detail = detail
        super().__init__("%s: %s" % (reason, detail) if detail else reason)


def strip_fence(text):
    """剥掉 ``` 围栏（有的模型爱把 JSON 包起来）。"""
    text = text.strip()
    if not text.startswith("```"):
        return text
    body = text.split("\n", 1)[1] if "\n" in text else ""
    if body.rstrip().endswith("```"):
        body = body.rstrip()[:-3]
    return body.strip()


def loads_json(content):
    """三级提取：直接解 → 剥围栏 → 取首尾花括号之间。

    公开的：助手那一层也用它解析回包，不另抄一份——抄了迟早会分叉。
    """
    text = content.strip()
    candidates = [text]
    fenced = strip_fence(text)
    if fenced != text:
        candidates.append(fenced)
    if "{" in text and "}" in text:
        candidates.append(text[text.index("{"): text.rindex("}") + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (ValueError, TypeError):
            continue
    raise LLMError("bad_json", content.strip()[:200])


def _digits_in(text, names):
    """散文中出现的数字 token（样本名里的不算，先掩码）。"""
    masked, _ = guard.mask_names(text, names)
    return guard.contains_digits(masked)


def parse_prose(content, names=()):
    """把模型回包解析成 {"总体评述", "成因分析", "建议"}，不合规抛 LLMError。"""
    data = loads_json(content)
    if not isinstance(data, dict):
        raise LLMError("not_object", type(data).__name__)

    extra = [key for key in data if key not in PROSE_FIELDS]
    if extra:
        raise LLMError("extra_field", "、".join(sorted(extra)))
    missing = [key for key in PROSE_FIELDS if key not in data]
    if missing:
        raise LLMError("missing_field", "、".join(missing))

    for field in ("总体评述", "成因分析"):
        value = data[field]
        if not isinstance(value, str) or not value.strip():
            raise LLMError("bad_type", field)
        if len(value) > MAX_LEN[field]:
            raise LLMError("too_long", field)

    advice = data["建议"]
    if not isinstance(advice, list) or not advice:
        raise LLMError("bad_type", "建议")
    for item in advice:
        if not isinstance(item, str) or not item.strip():
            raise LLMError("bad_type", "建议")
    if not ADVICE_MIN <= len(advice) <= ADVICE_MAX:
        raise LLMError("bad_type", "建议条数 %d" % len(advice))
    if any(len(item) > MAX_ADVICE_LEN for item in advice):
        raise LLMError("too_long", "建议")

    bad = []
    for field in ("总体评述", "成因分析"):
        bad += _digits_in(data[field], names)
    for item in advice:
        bad += _digits_in(item, names)
    if bad:
        raise LLMError("digits_in_prose", "、".join(sorted(set(bad))))

    return {"总体评述": data["总体评述"].strip(),
            "成因分析": data["成因分析"].strip(),
            "建议": [item.strip() for item in advice]}


def build_messages(payload, fixup=""):
    """拼提示词。payload 由 narrative.build_payload 产出，数值都是字符串。"""
    body = json.dumps(payload, ensure_ascii=False, indent=2)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE % body}]
    if fixup:
        messages.append({"role": "user", "content": fixup})
    return messages


def chat(messages, base_url, api_key, model, timeout=30.0,
         opener=None, use_proxy=True):
    """调一次 /chat/completions，返回回复正文。没配密钥就一个字节都不发。"""
    if not api_key:
        raise LLMError("no_api_key")

    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({"model": model, "messages": messages, "temperature": 0},
                      ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json",
               "Authorization": "Bearer %s" % api_key,
               # 有些网关会拒绝 urllib 的默认 UA
               "User-Agent": "crimp-measure/1.0"}
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")

    if opener is None:
        # 内网端点遇到公司代理会 502，所以要留一条绕过代理的路
        opener = (urllib.request.build_opener() if use_proxy
                  else urllib.request.build_opener(urllib.request.ProxyHandler({})))

    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise LLMError("http_%d" % exc.code, detail)
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise LLMError("timeout", str(exc.reason))
        raise LLMError("network", str(exc.reason))
    except TimeoutError:
        raise LLMError("timeout", "读取超时")

    try:
        data = json.loads(raw)
        content = data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise LLMError("bad_response_json", raw.strip()[:200])
    if not isinstance(content, str):
        raise LLMError("bad_response_shape", type(content).__name__)
    return content


def ask(payload, base_url=None, api_key=None, model=None, timeout=None,
        names=(), attempts=2, opener=None, use_proxy=True):
    """要那几段散文。

    格式类错误重试一次（并把违规之处回喂），传输类错误直接抛——
    401/超时重试没有意义，只会让整批等待翻倍。
    """
    base_url = base_url or config.LLM_BASE_URL
    api_key = config.LLM_API_KEY if api_key is None else api_key
    model = model or config.LLM_MODEL
    timeout = config.LLM_TIMEOUT if timeout is None else timeout

    fixup = ""
    for attempt in range(1, attempts + 1):
        content = chat(build_messages(payload, fixup), base_url, api_key,
                       model, timeout=timeout, opener=opener, use_proxy=use_proxy)
        try:
            prose = parse_prose(content, names=names)
        except LLMError as exc:
            if exc.reason not in CORRECTABLE or attempt == attempts:
                raise
            fixup = ("上一次回答违反了规则：%s（%s）。请重写，"
                     "整份回答里不得出现任何数字。"
                     % (HINT.get(exc.reason, exc.reason), exc.detail))
            continue
        return {"prose": prose, "attempts": attempt, "model": model}
    raise LLMError("bad_json")

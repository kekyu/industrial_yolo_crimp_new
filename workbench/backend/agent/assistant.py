# -*- coding: utf-8 -*-
"""问答主循环：提示词 → 模型 → 调工具 → 再问 → 出回答。

一轮最多转 ``MAX_STEPS`` 步。模型可以连着查几次，也可以直接答——那是它自己有把握。

**协议是纯文本 JSON**，和 B2 的 ``llm.ask`` 走同一条路：

    查数据：{"tool": "failed_samples", "args": {"batch": 1}}
    回答：  {"answer": "这批有 [[#1]] 项未通过……"}

不用各家接口的 function calling：``llm.py`` 那套回包校验是按纯文本写的。

数字纪律照旧：模型只写句式，数字写成 ``[[#N]]``，收尾由 ``answer.compose``
替换 + 校验，不过就降级成数据直出。

**没有密钥时也照样有答案**：走 ``route`` 那条关键词通道，直接把数据摆出来。
"""
import json
import re

from workbench.backend.ai import ai_config as config
from workbench.backend.ai import llm
from workbench.backend.ai import narrative
from workbench.backend.agent import tools
from workbench.backend.agent.answer import compose

MAX_STEPS = 4
HISTORY_LIMIT = 6                   # 只带最近几条对话，免得提示词越滚越长

# 兜底通道里从问题里抠阈值用。阈值是用户给的**查询条件**，不是测量值。
_NUMBER_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")

# 递给模型的东西里**不含 ledger**：真值不递给它，它就只能抄占位符。
MODEL_VIEW = ("tool", "data", "note")

SYSTEM_PROMPT = """你是压接端子的质量助手。你只能基于工具返回的数据回答，工具没给的东西一律不许编。

可用工具：
%(catalog)s

每次回复只能是一个 JSON 对象，两种之一：
其一，查数据：{"tool": "工具名", "args": {"参数": 值}}
其二，回答用户：{"answer": "正文"}

硬性规则（违反会被程序拦下，整段作废，用户只会看到一张原始数据表）：
其一，正文里不得出现任何阿拉伯数字，全角数字、百分号前的数字也不行。
要引用数字，必须原样照抄工具返回里的占位符（形如 [[#N]]），程序会自动换成真实数值。
也不要用「一、」「二、」这类列表编号，用「其一」「其二」，或者直接分句。
其二，试样名可以原样照抄（含其中的字符），但不得改写、简写、杜撰。
其三，不许编造工具没返回的试样、指标、限值、成因或结论。判断不了就写「需要人工复核」。
其四，一次只输出一个 JSON 对象，前后不要有别的话。
其五，数据够回答了就直接给 {"answer"}，不要为了多查而多查。

回答要求：中文，简洁，先给结论再给细节。可以用 markdown 的粗体和小列表，
但不要在正文里罗列全部样本——那是页面面板的事。
"""

FIXUP_TOOL = ("上一次调工具失败了：%s\n"
              "请换一个参数重试，或者直接用已有的数据回答。")
TOOL_RESULT_HEAD = "工具返回如下（数字都是占位符，引用时原样照抄）：\n"
FIXUP_JSON = "上一次回复不是合规的 JSON 对象（%s）。请只输出一个 JSON 对象。"

# 没有模型时的兜底话术（一个数字都没有，可以直接给用户）
HELP_TEXT = ("没能确定要查什么。可以试试这样问：\n"
             "- 这批哪些样本超标？\n"
             "- 这批一共有多少样本、多少项指标？\n"
             "- 某个试样的 CWM 和 CH 是多少？\n"
             "- 出这份诊断报告。")
NO_DATA_TEXT = "库里还没有数据。先在页面上点「导入本批数据」。"

# 比较符的口语说法 → 符号。兜底通道用，模型那条路走 tools.OPS
OPERATOR_WORDS = (("超过", ">"), ("大于", ">"), ("高于", ">"), (">", ">"),
                  ("小于", "<"), ("低于", "<"), ("<", "<"),
                  ("等于", "="), ("=", "="))
# 关键词 → 工具。顺序有讲究：前面先匹配
ROUTE_KEYWORDS = (("超标", "failed_samples"), ("不合格", "failed_samples"),
                  ("未通过", "failed_samples"), ("fail", "failed_samples"),
                  ("对比", "compare_batches"), ("上一批", "compare_batches"),
                  ("报告", "get_report"), ("批次列表", "list_batches"),
                  ("有几批", "list_batches"), ("汇总", "batch_summary"),
                  ("统计", "batch_summary"), ("中位", "batch_summary"),
                  ("多少", "batch_summary"), ("怎么样", "batch_summary"))

# 回包这类错误可以"再说一遍"纠正；传输类不行
CORRECTABLE = ("bad_json", "not_object", "bad_shape", "bad_type",
               "missing_field", "extra_field")

# 原因码 → 一句给用户看的中文（都不含数字）
REASON_TEXT = dict(narrative.REASON_TEXT)
REASON_TEXT.update({
    "bad_shape": "模型回包结构不对（tool 和 answer 只能给一个）",
    "steps_exhausted": "查询次数用完了，模型还没给出回答",
    "empty_question": "问题为空",
    "no_model": "没调用模型（命令行指定），直接给数据",
    "routed": "没有模型可用，按关键词直接查了数据",
})
_UNKNOWN_REASON = "接口不可用"


def reason_text(code):
    """原因码 → 中文。http_401 这类带数字的码不进正文。"""
    if not code:
        return ""
    if code.startswith("http_"):
        return "接口返回错误"
    return REASON_TEXT.get(code, _UNKNOWN_REASON)


def parse_decision(content):
    """模型回包 → ("tool", {...}) 或 ("answer", "正文")。不合规抛 llm.LLMError。"""
    data = llm.loads_json(content)
    if not isinstance(data, dict):
        raise llm.LLMError("not_object", type(data).__name__)

    has_answer, has_tool = "answer" in data, "tool" in data
    if has_answer == has_tool:          # 都给了或都没给
        raise llm.LLMError("bad_shape", "tool 与 answer 必须恰好给一个")

    if has_answer:
        text = data["answer"]
        if not isinstance(text, str) or not text.strip():
            raise llm.LLMError("bad_type", "answer")
        return "answer", text.strip()

    name = data["tool"]
    args = data.get("args")
    if args is None:
        args = {}
    if not isinstance(name, str) or not name.strip():
        raise llm.LLMError("bad_type", "tool")
    if not isinstance(args, dict):
        raise llm.LLMError("bad_type", "args")
    return "tool", {"tool": name.strip(), "args": args}


def build_messages(question, batch=None, history=(), catalog=None):
    """系统提示词 + 最近的对话 + 这一句。"""
    messages = [{"role": "system",
                 "content": SYSTEM_PROMPT % {"catalog": catalog or tools.catalog_text()}}]
    for item in list(history)[-HISTORY_LIMIT:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": str(content)})
    hint = "当前选中的批次 id：%s\n\n" % batch if batch is not None else ""
    messages.append({"role": "user", "content": "%s用户的问题：%s" % (hint, question)})
    return messages


def ask_model(messages, chat=None, base_url=None, api_key=None, model=None,
              timeout=None, **kwargs):
    """调一次模型。chat 可注入（测试用），签名与 llm.chat 一致。"""
    chat = chat or llm.chat
    return chat(messages,
                base_url=base_url or config.LLM_BASE_URL,
                api_key=config.LLM_API_KEY if api_key is None else api_key,
                model=model or config.LLM_MODEL,
                timeout=config.LLM_TIMEOUT if timeout is None else timeout,
                **kwargs)


def for_model(call):
    """递给模型的那份：去掉 ledger（真值）和 names。"""
    return {key: call.get(key, "") for key in MODEL_VIEW}


def route(db, question, batch=None):
    """没模型时的应急通道：按关键词猜一个工具，返回 (工具名, 参数)。"""
    batches = db.list_batches()
    if not batches:
        return None, {}
    row = tools.batch_of(db, batch) if batch is not None else batches[0]
    text = str(question or "")

    # 提到了具体试样名就去看那个试样
    flat = " ".join(text.split())
    for sample in db.list_samples(row["id"]):
        if " ".join(sample["name"].split()) in flat:
            return "sample_detail", {"batch": row["id"], "name": sample["name"]}

    # 指标 + 比较符 + 数字 → 条件筛选
    metric = next((name for name in db.metric_names(row["id"]) if name in text), None)
    operator = next((symbol for word, symbol in OPERATOR_WORDS if word in text), None)
    number = _NUMBER_RE.search(text)
    if metric and operator and number:
        return "find_samples", {"batch": row["id"], "metric": metric,
                                "op": operator, "value": float(number.group(0))}

    for word, name in ROUTE_KEYWORDS:
        if word in text:
            return name, {"batch": row["id"]}
    return None, {}


def run(db, question, batch=None, history=(), chat=None, use_llm=True,
        max_steps=MAX_STEPS, **llm_kwargs):
    """问一句，返回一份可以原样发给前端的字典。"""
    question = str(question or "").strip()
    book = tools.Ledger()
    for item in list(history)[-HISTORY_LIMIT:]:
        if item.get("role") == "assistant" and item.get("content"):
            book.adopt(item["content"])

    calls = []
    names = []
    result = {"tool_calls": calls, "steps": 0, "tool_calls_count": 0,
              "reason": "", "reason_text": "", "names": names,
              "ledger": book.as_dict()}

    if not question:
        return _finish(result, answer_text=HELP_TEXT, mode="help", ok=False,
                       reason="empty_question", book=book, calls=calls,
                       names=names)

    reason = ""
    if use_llm:
        messages = build_messages(question, batch=batch, history=history)
        for step in range(1, max_steps + 1):
            result["steps"] = step
            content = ""
            try:
                content = ask_model(messages, chat=chat, **llm_kwargs)
                kind, payload = parse_decision(content)
            except llm.LLMError as exc:
                reason = exc.reason
                if exc.reason not in CORRECTABLE or step == max_steps:
                    break
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user",
                                 "content": FIXUP_JSON % reason_text(exc.reason)})
                continue
            if kind == "answer":
                got = compose(payload, book, calls, names)
                return _finish(result, answer_text=got["answer"], mode=got["mode"],
                               ok=got["numbers_ok"], reason=got["reason"],
                               book=book, calls=calls, names=names, extra=got)
            before = len(book.entries)
            try:
                call = tools.call(db, payload["tool"], payload["args"], book=book)
            except tools.ToolError as exc:
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": FIXUP_TOOL % exc})
                continue
            calls.append({"tool": call["tool"], "args": call["args"],
                          "data": call["data"], "note": call["note"],
                          "keys": [entry["key"] for entry in book.entries[before:]]})
            names[:] = sorted(set(names) | set(call["names"]))
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user",
                             "content": TOOL_RESULT_HEAD
                             + json.dumps(for_model(call), ensure_ascii=False)})
        else:
            reason = "steps_exhausted"
    else:
        reason = "no_model"

    note = ""
    if reason in ("no_api_key", "no_model", "network", "timeout"):
        name, args = _safe_route(db, question, batch=batch)
        if name:
            before = len(book.entries)
            try:
                call = tools.call(db, name, args, book=book)
            except tools.ToolError:
                pass
            else:
                calls.append({"tool": call["tool"], "args": call["args"],
                              "data": call["data"], "note": call["note"],
                              "keys": [entry["key"]
                                       for entry in book.entries[before:]]})
                names[:] = sorted(set(names) | set(call["names"]))
                note = "%s；已按关键词直接查了数据" % reason_text(reason)

    if not calls:
        if not db.list_batches():
            return _finish(result, answer_text=NO_DATA_TEXT, mode="help",
                           ok=False, reason="no_data", book=book, calls=calls,
                           names=names)
        return _finish(result, answer_text=HELP_TEXT, mode="help", ok=False,
                       reason=reason or "steps_exhausted", book=book, calls=calls,
                       names=names)

    got = compose("", book, calls, names)     # 数据直出
    return _finish(result, answer_text=got["answer"], mode=got["mode"], ok=False,
                   reason=reason or got["reason"], book=book, calls=calls,
                   names=names, extra=got, note=note)


def _safe_route(db, question, batch):
    """兜底通道也怕用户给了一个不存在的批次 id——猜不出来就当猜不出来。"""
    try:
        return route(db, question, batch=batch)
    except tools.ToolError:
        return None, {}


def _finish(result, answer_text, mode, ok, reason, book, calls, names, extra=None,
            note=""):
    """收口，把该带的东西带上。"""
    extra = extra or {}
    result.update({"answer": answer_text, "mode": mode, "numbers_ok": bool(ok),
                   "reason": reason,
                   "reason_text": note or reason_text(reason),
                   "tool_calls_count": len(calls),
                   "names": list(names), "ledger": book.as_dict(),
                   "used": extra.get("used", []),
                   "unknown": extra.get("unknown", []),
                   "checked": extra.get("checked", 0)})
    return result

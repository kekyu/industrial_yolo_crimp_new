# -*- coding: utf-8 -*-
"""回答的组装：把模型写的句子和程序登记的数值拼起来，整篇过一遍 guard。

模型只写句式，数字写成占位符 ``[[#7]]``。这里做三件事：

1. **替换**：``[[#7]]`` 换成 ``503.03``。真值只在 ledger 里，模型手里没有。
2. **登记**：工具登记过的每个数值都进白名单。
3. **校验**：``guard.check`` 扫全篇，除了白名单里的数值和样本名，不许再有别的数字。

**校验不过就降级成数据直出**：把工具返回排成表格贴出来，不带模型的话。
用户照样拿到正确答案，只是少了人话；绝不给一份没校验过的回答。
"""
import re

from workbench.backend.ai import guard
from workbench.backend.agent import tools

# 故意放宽到"#后面什么都收"：提示词里的示例是 [[#N]]，模型可能原样抄回来。
PLACEHOLDER_RE = re.compile(r"\[\[(#[^\[\]]*)\]\]")

# 直出时每种工具的小标题（都不含数字）
TOOL_TITLES = {
    "list_batches": "批次列表",
    "batch_summary": "批次汇总",
    "failed_samples": "超标清单",
    "find_samples": "符合条件的样本",
    "sample_detail": "试样明细",
    "compare_batches": "两批对比",
    "get_report": "诊断报告摘要",
    "generate_report": "出报告结果",
}

# 说清楚为什么退成了直出——这句话会摆在回答最上面
REASON_TEXT = {
    "unknown_placeholder": "模型引用的数字编号在本次查询里不存在",
    "unknown_numbers": "模型自己写了数字，无法追溯到工具输出",
    "empty": "模型没有给出内容",
}

FALLBACK_HEAD = "**以下是工具直接查到的数据**（模型的话没能通过逐位校验：%s）。"

# 这些字段已经在标题里说过了，直出时不再重复
SKIP_FIELDS = ("批次id", "批次名")


def fill(text, ledger):
    """把占位符换成真值。返回 {"text", "unknown", "used"}。"""
    used = []

    def replace(match):
        key = match.group(1)
        entry = ledger.get(key)
        if entry is None:
            return match.group(0)
        used.append(key)
        return entry["value"]

    unknown = [key for key in PLACEHOLDER_RE.findall(text) if key not in ledger]
    return {"text": PLACEHOLDER_RE.sub(replace, str(text)),
            "unknown": unknown, "used": used}


def data_dump(results, ledger, reason=""):
    """降级用：把工具返回排成 markdown。返回 (正文, 白名单片段)。"""
    lines = [FALLBACK_HEAD % REASON_TEXT.get(reason, "数字对不上")]
    segments = []
    for result in results or []:
        title = TOOL_TITLES.get(result.get("tool"), result.get("tool", ""))
        lines.append("")
        lines.append("### %s" % title)
        for line in _lines_for(tools.resolve(result.get("data", {}), ledger)):
            lines.append(line)
            if line.strip():
                segments.append(line)
        if result.get("note"):
            lines.append(result["note"])
            segments.append(result["note"])
    return "\n".join(lines) + "\n", segments


def _lines_for(data, indent="- "):
    """一份工具返回 → markdown 行。"""
    lines = []
    for key, value in data.items():
        if key in SKIP_FIELDS:
            continue
        if isinstance(value, list) and value and isinstance(value[0], dict):
            lines.append("")
            lines.append("%s：" % key)
            lines.append("")
            lines.extend(_table(value))
        elif isinstance(value, dict):
            lines.append("%s：" % key)
            lines.extend(_lines_for(value, indent="  - "))
        elif isinstance(value, list):
            lines.append("%s%s：%s" % (indent, key,
                                      "、".join(str(item) for item in value) or "无"))
        else:
            lines.append("%s%s：%s" % (indent, key, value))
    return lines


def _table(rows):
    """排成表格。列取所有行的并集。"""
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    lines = ["| %s |" % " | ".join(keys),
             "|%s" % ("---|" * len(keys))]
    for row in rows:
        lines.append("| %s |" % " | ".join(str(row.get(key, "")) for key in keys))
    return lines


def compose(text, book, results=(), names=()):
    """装出最终回答。返回的 mode 是 "prose"（模型的话）或 "data"（数据直出）。"""
    text = (text or "").strip()
    if not text:
        return _fallback(book, results, names, "empty", [])

    filled = fill(text, book.as_dict())
    if filled["unknown"]:
        return _fallback(book, results, names, "unknown_placeholder",
                         filled["unknown"])

    report = guard.check(filled["text"], book.segments(), names)
    if not report["ok"]:
        return _fallback(book, results, names, "unknown_numbers",
                         [item["token"] for item in report["unknown"]], report)

    return {"answer": filled["text"], "mode": "prose", "numbers_ok": True,
            "used": filled["used"], "unknown": [], "reason": "",
            "checked": report["checked"]}


def _fallback(book, results, names, reason, unknown, report=None):
    markdown, segments = data_dump(results, book, reason=reason)
    guard.assert_numbers(markdown, segments, names)
    return {"answer": markdown, "mode": "data", "numbers_ok": False,
            "used": [], "unknown": list(unknown), "reason": reason,
            "checked": (report or {}).get("checked", 0)}

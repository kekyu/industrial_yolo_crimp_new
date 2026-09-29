# -*- coding: utf-8 -*-
"""报告数字校验：保证报告里的每个数字都能指回程序写下的那句话。

为什么不能直接扫 ``\\d+``：**样本名本身就是数字串**（``1.27.902144.公2 7#``）。
朴素扫描会把名字里的数字判成"来路不明的数字"，每一篇报告都会失败。
所以先把样本名整段挖掉，再扫描剩下的部分。

注意是**整段挖掉**，不是"名字里出现过的数字都放行"——后者会把裸写的
``1.31`` 也放过。

判等是**字符串级全等**，不是数值相等：``226.36`` 与 ``226.360`` 不等，
所以"多写一位小数"会被抓住。这正是"逐位一致"能机器判定的原因。

纯函数，不做任何 IO（对齐 geometry.py 的定位）。
"""
import re
import unicodedata

# 掩码占位符：非数字、非点，天然是 token 边界
PLACEHOLDER = "\x01"

# 数字 token：以数字开头，允许前导符号和内部小数点。
# 前一位是数字或点时不吃符号，这样 "11.33-11.35" 里的减号不会被当成负号。
_NUM_RE = re.compile(r"(?<![0-9.])[+-]?[0-9][0-9.]*")
# 前导小数点（".5"），不补 0 会被上面的 lookbehind 连首位数字一起跳过
_LEAD_DOT_RE = re.compile(r"(?<![0-9])\.(?=[0-9])")


class GuardError(AssertionError):
    """报告里出现了来路不明的数字。unknown 是违规 token 的明细。"""

    def __init__(self, report):
        self.report = report
        self.unknown = report["unknown"]
        tokens = "、".join(u["token"] for u in self.unknown)
        super().__init__("报告里有 %d 个数字对不上上游输出：%s" % (len(self.unknown), tokens))


def canon(text):
    """规范化文本，扫描前必须先过这一步。

    NFKC 把全角数字、全角句点、全角百分号折成 ASCII（顺带把 ① 折成 1，
    所以用圈号伪装的有序列表也会被抓住）；再把前导小数点补成 "0.5"。
    """
    return _LEAD_DOT_RE.sub("0.", unicodedata.normalize("NFKC", text))


def mask_names(text, names):
    """把样本名整段挖成占位符，返回 (掩码后的文本, 命中次数)。

    名字内部的连续空白折叠成一个 ``\\s+`` 再匹配：CSV 里 23/66 个名字含
    多个连续空格（如 ``2.  27     913510   母1    #3``），而模型转述时
    只会写单空格。
    """
    masked = canon(text)
    hits = 0
    for name in sorted(names, key=len, reverse=True):   # 长名优先，免得短名先吃掉一截
        parts = canon(name).split()
        if not parts:
            continue
        pattern = re.compile(r"\s+".join(re.escape(p) for p in parts))
        masked, count = pattern.subn(PLACEHOLDER, masked)
        hits += count
    return masked, hits


def tokens(text):
    """取出数字 token，返回 [(token, 起始下标)]。传入的应当是已 canon 的文本。

    末尾孤立的句点剥掉（"400." → "400"），否则句末句号会粘进 token。
    """
    found = []
    for match in _NUM_RE.finditer(text):
        token = match.group(0).rstrip(".")
        if token:
            found.append((token, match.start()))
    return found


def contains_digits(text):
    """文本里出现的数字 token 列表，空列表表示不含阿拉伯数字。"""
    return [token for token, _ in tokens(canon(text))]


def allowed(segments, names):
    """白名单 = 已发出的锁定句里、掩掉样本名之后剩下的数字 token。

    刻意从"**已经写进报告的那些句子**"推导，而不是从事数字典推导：
    验收要证的是"报告里每个数字都能指回程序写下的某句话"，
    前者是**痕迹**，后者只是程序**有能力**写出这些数，不是一回事。
    """
    ok = set()
    for segment in segments:
        masked, _ = mask_names(segment, names)
        ok.update(token for token, _ in tokens(masked))
    return ok


def _locate(text, pos):
    """pos 处的行号与整行文本（都基于 canon + 掩码之后的文本）。"""
    line = text.count("\n", 0, pos) + 1
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    if end < 0:
        end = len(text)
    return line, text[start:end].strip()


def check(markdown, segments, names):
    """校验整篇报告。

    返回 {"ok", "unknown", "checked", "masked"}；unknown 每项含
    token / offset / line / context。offset 与 line 以规范化后的文本为准。
    """
    masked, masked_count = mask_names(markdown, names)
    ok = allowed(segments, names)

    unknown = []
    checked = 0
    for token, pos in tokens(masked):
        checked += 1
        if token not in ok:
            line, context = _locate(masked, pos)
            unknown.append({"token": token, "offset": pos,
                            "line": line, "context": context})

    return {"ok": not unknown, "unknown": unknown,
            "checked": checked, "masked": masked_count}


def assert_numbers(markdown, segments, names):
    """check 的断言版：有来路不明的数字就抛 GuardError。"""
    report = check(markdown, segments, names)
    if not report["ok"]:
        raise GuardError(report)
    return report


def assert_digit_free(text):
    """断言一段原文不含阿拉伯数字。给"不经模板、直接写进报告"的行把关。

    中文数字（一、二、三……）放行——它们不携带测量值。
    """
    bad = contains_digits(text)
    if bad:
        raise AssertionError("这段原文里出现了数字，必须走 Locked 模板登记：%s -> %s"
                             % (text, "、".join(bad)))

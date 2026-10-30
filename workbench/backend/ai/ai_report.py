# -*- coding: utf-8 -*-
"""B2 主流程：读上游测量结果 → 模板拼正文 →（可选）模型补成因建议 → 逐位校验 → 落盘。

两种入口：
    run(csv_path=...)           —— 从 CSV 读（agent 的 generate_report 工具用）
    run_from_samples(samples)   —— 直接接工作台 measures 转成的样本列表（API 用）

产物两份，内容同源：
    out/ai_report.md     给人看的报告
    out/ai_report.json   给面板读的结构化版本（数值同样是字符串，与上游逐字一致）

**数值只读**由两道保证：模板层（含数字的句子只从 narrative.Locked 出去）
与产物层（guard 扫全篇，每个数字都要能指回程序写下的某句话）。
模型只在 `>` 引用块里写字，它碰不到任何数字。
"""
import json
from datetime import datetime
from pathlib import Path

from workbench.backend.ai import ai_config as config
from workbench.backend.ai import guard
from workbench.backend.ai import llm
from workbench.backend.ai import metrics
from workbench.backend.ai import narrative

CSV_NAME = "result.csv"
SCHEMA = "crimp.ai_report/1"


def _timestamp(moment=None):
    return (moment or datetime.now()).strftime("%Y-%m-%d %H:%M")


def build_json_artifact(samples, judgement, generated_at, source, limits_source,
                        stat, llm_info, guard_report):
    """面板读的那份。数值一律字符串，和 CSV 单元格逐字一致。"""
    numbers = narrative.numbering(samples)
    return {
        "schema": SCHEMA,
        "generated_at": generated_at,
        "source": source,
        "unit": judgement["unit"],
        "limits": {"source": limits_source,
                   "configured": judgement["configured"],
                   "applied": judgement["applied"],
                   "unit": judgement["limits_unit"],
                   "reason": judgement["reason"]},
        "counts": stat,
        "samples": [
            {"no": numbers[index], "sample": sample["sample"],
             "status": sample["status"],
             "metrics": [dict(metric) for metric in sample["metrics"]]}
            for index, sample in enumerate(samples)
        ],
        "failed": [
            {"no": numbers[index], "sample": sample["sample"], **metric}
            for index, sample in enumerate(samples)
            for metric in sample["metrics"]
            if metric["pass"] == metrics.FAIL
            and (judgement["applied"] or metric.get("rule"))
        ],
        "llm": dict(llm_info),
        "guard": guard_report,
    }


def make_report(samples, judgement, generated_at, source, limits_source,
                prose=None, llm_info=None, stat=None, batch=None, params=None):
    """渲染 + 校验。返回字典；校验不过就退回纯模板再出一遍。"""
    names = [sample["sample"] for sample in samples]
    llm_info = dict(llm_info or {"used": False, "model": "", "attempts": 0,
                                 "reason": "no_llm"})
    stat = stat or narrative.counts(samples)

    def render(text):
        return narrative.render_batch(samples, judgement, generated_at, source,
                                      limits_source, prose=text,
                                      llm_reason=llm_info["reason"],
                                      batch=batch, params=params,
                                      llm_info=llm_info)

    markdown, segments = render(prose)
    guard_report = guard.check(markdown, segments, names)

    if not guard_report["ok"] and prose is not None:
        # 接口层已经拦过一道，这里再拦一道：模型的字里仍然混进了数字，
        # 就把报告整份退回纯模板重出一遍，并如实记下原因。
        llm_info.update({"used": False, "reason": "digits_in_prose"})
        markdown, segments = render(None)
        guard_report = guard.check(markdown, segments, names)

    # 到这里还不过，就只剩程序自己的 bug（漏登记了一句锁定句）。
    # 宁可炸掉，也不能落盘一份没校验过的报告。
    guard.assert_numbers(markdown, segments, names)

    artifact = build_json_artifact(samples, judgement, generated_at, source,
                                   limits_source, stat, llm_info, guard_report)
    artifact["batch"] = dict(batch or {})
    artifact["params"] = dict(params or {})
    artifact["markdown"] = markdown
    artifact["segments"] = segments
    return artifact


def write_artifacts(artifact, out_dir):
    """写两份产物，返回 (md 路径, json 路径)。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    md_path = out_dir / config.AI_REPORT_MD
    json_path = out_dir / config.AI_REPORT_JSON

    md_path.write_text(artifact["markdown"], encoding="utf-8")
    payload = {key: value for key, value in artifact.items()
               if key not in ("markdown", "segments")}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    return md_path, json_path


def _limits_source_text(limits, limits_path):
    if limits is None:
        return "%s（不存在）" % limits_path.name
    if "示例值" in limits.get("note", ""):
        return "%s（随包示例值，不是真实规格）" % limits_path.name
    return limits_path.name


def _run_core(samples, limits, unit, generated_at, source, limits_path,
              out_dir, use_llm, ask, model, base_url, api_key, timeout,
              use_proxy, batch=None, params=None):
    """核心流程：samples 已是统一指标格式。返回结果字典。"""
    judgement = metrics.apply_limits(samples, limits, unit)
    stat = narrative.counts(samples)
    limits_source = _limits_source_text(limits, limits_path)

    llm_info = {"used": False, "model": model or config.LLM_MODEL,
                "attempts": 0, "reason": "no_llm"}
    prose = None
    if use_llm:
        payload = narrative.build_payload(samples, judgement, generated_at)
        asker = ask or llm.ask
        try:
            answer = asker(payload,
                           base_url=base_url, api_key=api_key, model=model,
                           timeout=timeout, use_proxy=use_proxy,
                           names=[s["sample"] for s in samples])
        except llm.LLMError as exc:
            # 没密钥、超时、回包不合规……一律降级成纯模板报告，不中断流程
            llm_info.update({"reason": exc.reason})
        except Exception as exc:                       # noqa: BLE001 - 兜底降级
            llm_info.update({"reason": "unexpected", "detail": str(exc)[:200]})
        else:
            prose = answer["prose"]
            llm_info.update({"used": True, "model": answer.get("model", ""),
                             "attempts": answer.get("attempts", 1)})

    artifact = make_report(samples, judgement, generated_at, source,
                           limits_source, prose=prose, llm_info=llm_info,
                           stat=stat, batch=batch, params=params)
    md_path, json_path = write_artifacts(artifact, out_dir)
    return {"artifact": artifact, "md_path": md_path, "json_path": json_path,
            "samples": samples, "judgement": judgement, "stat": stat}


def run(csv_path=None, out_dir=None, limits_path=None, use_llm=True,
        ask=None, generated_at=None, model=None, base_url=None,
        api_key=None, timeout=None, use_proxy=True, batch=None, params=None):
    """从 CSV 跑一遍完整流程（agent 的 generate_report 工具用）。"""
    csv_path = Path(csv_path or (config.DATA_DIR / CSV_NAME))
    if not csv_path.is_file():
        raise FileNotFoundError("找不到上游结果 %s，先跑 measure.py。" % csv_path)
    out_dir = Path(out_dir or config.DATA_DIR)
    limits_path = Path(limits_path or config.LIMITS_PATH)
    generated_at = generated_at or _timestamp()

    samples = metrics.from_result_csv(csv_path)
    limits = metrics.load_limits(limits_path)
    unit = metrics.unit_of(samples)
    return _run_core(samples, limits, unit, generated_at, str(csv_path),
                     limits_path, out_dir, use_llm, ask, model, base_url,
                     api_key, timeout, use_proxy, batch=batch, params=params)


def run_from_samples(samples, out_dir=None, limits_path=None, use_llm=True,
                     ask=None, generated_at=None, source="workbench",
                     model=None, base_url=None, api_key=None, timeout=None,
                     use_proxy=True, batch=None, params=None):
    """直接接工作台 measures 转成的样本列表（统一指标格式）。

    samples: [{"sample", "status", "metrics": [{name, value, unit, pass}]}]
    返回结果字典，artifact 里含 markdown 与结构化数据。
    """
    out_dir = Path(out_dir or config.DATA_DIR)
    limits_path = Path(limits_path or config.LIMITS_PATH)
    generated_at = generated_at or _timestamp()

    limits = metrics.load_limits(limits_path)
    unit = metrics.unit_of(samples)
    return _run_core(samples, limits, unit, generated_at, source,
                     limits_path, out_dir, use_llm, ask, model, base_url,
                     api_key, timeout, use_proxy, batch=batch, params=params)

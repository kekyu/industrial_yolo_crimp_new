# -*- coding: utf-8 -*-
"""把已入库的诊断报告排成 PDF —— 图片固定放在正文最前，每样一行。

数值只读：所有内容都来自 ai_report 的 artifact 与库里的样本行，
这里只搬运、不重算、也不重新判定。markdown 版仍是唯一的"数值只读"产物，
这批 PDF 是它的打印版：章节文字取自 markdown，表格与缩略图按结构化数据重建。
"""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)
from xml.sax.saxutils import escape

from workbench.backend.ai import metrics
from workbench.backend.ai import narrative

# 中文字体：优先微软雅黑，其次黑体、宋体；Linux 用文泉驿/Noto；
# 都没有就退回 Helvetica（仅英文可读，中文会变方块）。
_FONT_CANDIDATES = [
    ("MSYH", r"C:\Windows\Fonts\msyh.ttc", 0),
    ("SIMHEI", r"C:\Windows\Fonts\simhei.ttf", None),
    ("SIMSUN", r"C:\Windows\Fonts\simsun.ttc", 0),
    ("DENG", r"C:\Windows\Fonts\Deng.ttf", None),
    # Linux（Ubuntu/Debian）。文泉驿是中文专用字体；Noto CJK 与 AR PL UMing
    # 是 .ttc 合集：Noto 索引 2 为简体（SC），UMing 索引 0 为简体（CN）。
    ("WQYZH", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
    ("WQYMH", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
    ("NOTOSC", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("NOTOSERIF", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 2),
    ("UMING", "/usr/share/fonts/truetype/arphic/uming.ttc", 0),
]
_FONT = ""


def _font():
    global _FONT
    if _FONT:
        return _FONT
    for name, path, index in _FONT_CANDIDATES:
        candidate = Path(path)
        if not candidate.is_file():
            continue
        try:
            if index is None:
                pdfmetrics.registerFont(TTFont(name, str(candidate)))
            else:
                pdfmetrics.registerFont(TTFont(name, str(candidate),
                                               subfontIndex=index))
        except Exception:
            continue
        _FONT = name
        return _FONT
    _FONT = "Helvetica"
    return _FONT


def _styles():
    font = _font()
    return {
        "title": ParagraphStyle("title", fontName=font, fontSize=17,
                                leading=24, spaceAfter=4),
        "meta": ParagraphStyle("meta", fontName=font, fontSize=9,
                               leading=14, textColor=colors.HexColor("#3c4452")),
        "h2": ParagraphStyle("h2", fontName=font, fontSize=12.5, leading=19,
                             spaceBefore=8, spaceAfter=4,
                             textColor=colors.HexColor("#12294d")),
        "h3": ParagraphStyle("h3", fontName=font, fontSize=10.5, leading=16,
                             spaceBefore=4, spaceAfter=2,
                             textColor=colors.HexColor("#1c3f74")),
        "body": ParagraphStyle("body", fontName=font, fontSize=9.2, leading=14),
        "quote": ParagraphStyle("quote", fontName=font, fontSize=9, leading=13.5,
                                leftIndent=10, textColor=colors.HexColor("#42526b")),
        "cell": ParagraphStyle("cell", fontName=font, fontSize=8, leading=11.5),
        "small": ParagraphStyle("small", fontName=font, fontSize=7.5, leading=11,
                                textColor=colors.HexColor("#61697a")),
    }


def _sections(markdown):
    """把 markdown 按 `## ` 切成 {标题: [行]}。"""
    out = {}
    current = None
    for line in str(markdown or "").splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            out[current] = []
        elif current is not None:
            out[current].append(line)
    return out


def _flow_lines(lines, styles):
    """章节行 → flowable。表格行跳过（表格另按结构化数据重建）。"""
    flow = []
    for raw in lines:
        text = raw.strip()
        if not text or text.startswith("|"):
            continue
        if text == "---":
            flow.append(Spacer(1, 3 * mm))
            continue
        if text.startswith("### "):
            flow.append(Paragraph(escape(text[4:]), styles["h3"]))
        elif text.startswith("> "):
            flow.append(Paragraph(escape(text[2:]), styles["quote"]))
        elif text.startswith("- "):
            flow.append(Paragraph("• " + escape(text[2:]), styles["body"]))
        else:
            flow.append(Paragraph(escape(text), styles["body"]))
    return flow


def _verdict_text(pass_value):
    return narrative.VERDICT_TEXT.get(pass_value, "未判定")


def _basis_text(metric):
    if metric.get("rule"):
        return "αw 规则"
    if metric.get("pass") == metrics.UNKNOWN or metric.get("limit") is None:
        return "未判定"
    return "限值"


def _thumb(image_path, box_w, box_h):
    """缩略图；文件缺失就画一个"无图片"占位，不让报告因此炸掉。"""
    path = Path(image_path) if image_path else None
    if path is None or not path.is_file():
        placeholder = Table([[Paragraph("无图片", _styles()["small"])]],
                            colWidths=[box_w], rowHeights=[box_h])
        placeholder.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef1f5")),
            ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#c3cbd8")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        return placeholder
    try:
        from PIL import Image as PILImage
        with PILImage.open(path) as handle:
            width, height = handle.size
    except Exception:
        width, height = 4, 3
    scale = min(box_w / float(width), box_h / float(height))
    return Image(str(path), width=width * scale, height=height * scale)


def _kv_table(item, styles):
    """两列信息表（键 / 值）。批次报告与单图报告共用。"""
    font = _font()
    data = [[Paragraph(escape(key), styles["cell"]),
             Paragraph(escape(str(value)), styles["cell"])]
            for key, value in item]
    table = Table(data, colWidths=[26 * mm, 142 * mm])
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#ccd4e0")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f2f5f9")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("FONTNAME", (0, 0), (-1, -1), font),
    ]))
    return table


def _info_table(artifact, batch, styles):
    item = [
        ("批次", "%s %s" % ((batch or {}).get("no", ""),
                            (batch or {}).get("name", ""))),
        ("批次时间", (batch or {}).get("created_at", "") or "未记录"),
        ("生成时间", artifact.get("generated_at", "")),
        ("判定单位", artifact.get("unit", "")),
        ("限值来源", (artifact.get("limits") or {}).get("source", "")),
        ("语言模型", ("已使用（%s）" % (artifact.get("llm") or {}).get("model", ""))
         if (artifact.get("llm") or {}).get("used") else "未使用"),
    ]
    return _kv_table(item, styles)


def _single_info_table(artifact, record, styles):
    """单图报告的信息表：数据来源是"某条检测记录"，不写批次字段。"""
    result_text = {"ok": "合格", "ng": "不合格"}
    item = [
        ("检测记录", "#%s" % (record or {}).get("id", "")),
        ("检测时间", (record or {}).get("created_at", "") or "未记录"),
        ("端子型号", (record or {}).get("article") or "未指定（全局限值）"),
        ("图片文件", (record or {}).get("image_name") or "未保存原图"),
        ("人工最终判定", result_text.get((record or {}).get("human_result"),
                                         "未判定")),
        ("算法判定", result_text.get((record or {}).get("algorithm_result"),
                                     "未判定")),
        ("生成时间", artifact.get("generated_at", "")),
        ("判定单位", artifact.get("unit", "")),
        ("限值来源", (artifact.get("limits") or {}).get("source", "")),
        ("语言模型", ("已使用（%s）" % (artifact.get("llm") or {}).get("model", ""))
         if (artifact.get("llm") or {}).get("used") else "未使用"),
    ]
    return _kv_table(item, styles)


def _sample_rows(samples, styles):
    """一、试样图片：每样一行，左缩略图、右说明。位置固定在正文最前。"""
    flow = []
    for sample in samples:
        path = sample.get("image_path") or sample.get("overlay_path") or ""
        thumb = _thumb(path, 46 * mm, 34 * mm)
        count = len(sample.get("metrics") or [])
        head = "%s %s" % (sample.get("no", ""), sample.get("name", ""))
        state = narrative._status_text(sample.get("status") or "")
        detail = "%s · %d 项指标" % (state, count) if count else state
        text = [Paragraph(escape(head), styles["body"]),
                Paragraph(escape(detail), styles["small"])]
        failed = [metric["name"] for metric in (sample.get("metrics") or [])
                  if metric.get("pass") == metrics.FAIL]
        if failed:
            text.append(Paragraph("未通过：" + escape("、".join(failed)),
                                  styles["small"]))
        row = Table([[thumb, text]], colWidths=[52 * mm, 116 * mm])
        row.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ]))
        flow.append(KeepTogether(row))
    return flow


def _detail_table(samples, styles):
    font = _font()
    head = ["序号", "试样", "指标", "数值", "单位", "判定", "判定依据"]
    data = [[Paragraph(escape(cell), styles["cell"]) for cell in head]]
    for sample in samples:
        for metric in sample.get("metrics") or []:
            data.append([
                Paragraph(escape(str(sample.get("no", ""))), styles["cell"]),
                Paragraph(escape(str(sample.get("name", ""))), styles["cell"]),
                Paragraph(escape(str(metric.get("name", ""))), styles["cell"]),
                Paragraph(escape(str(metric.get("value", ""))), styles["cell"]),
                Paragraph(escape(str(metric.get("unit", ""))), styles["cell"]),
                Paragraph(escape(_verdict_text(metric.get("pass"))), styles["cell"]),
                Paragraph(escape(_basis_text(metric)), styles["cell"]),
            ])
    table = Table(data, colWidths=[13 * mm, 52 * mm, 17 * mm,
                                   22 * mm, 14 * mm, 20 * mm, 30 * mm],
                  repeatRows=1)
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#ccd4e0")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("FONTNAME", (0, 0), (-1, -1), font),
    ]))
    return table


def _failed_lines(artifact, styles):
    flow = []
    failed = artifact.get("failed") or []
    if not failed:
        flow.append(Paragraph("本次检测未发现未通过的指标项。", styles["body"]))
        return flow
    for item in failed:
        kind = "上限" if item.get("kind") == "upper" else "下限"
        sentence = ("%s %s：%s = %s %s，%s %s，判定为不合格。" % (
            item.get("no", ""), item.get("sample", ""), item.get("name", ""),
            item.get("value", ""), item.get("unit", ""),
            kind, item.get("limit", "")))
        flow.append(Paragraph("• " + escape(sentence), styles["body"]))
    return flow


def build_pdf(artifact, samples, batch, out_path, report_id=None):
    """生成 PDF 并返回路径。artifact 来自 reports.artifact_json。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _styles()
    font = _font()
    batch_id = (batch or {}).get("id") or artifact.get("batch", {}).get("no", "")
    footer = "压接质量诊断报告 · 批次 %s · 报告 %s" % (
        batch_id, report_id if report_id is not None else "未入库")

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont(font, 7.5)
        canvas.setFillColor(colors.HexColor("#7b8496"))
        canvas.drawString(18 * mm, 10 * mm, footer)
        canvas.drawRightString(192 * mm, 10 * mm, "第 %d 页" % doc.page)
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(out_path), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=18 * mm,
        title="压接质量诊断报告", author="压接质量工作台")
    sections = _sections(artifact.get("markdown", ""))
    flow = [Paragraph("压接质量诊断报告", styles["title"]), Spacer(1, 2 * mm)]
    flow.append(_info_table(artifact, batch, styles))
    flow.append(Spacer(1, 4 * mm))

    # 图片固定放在最前
    flow.append(Paragraph("一、试样图片", styles["h2"]))
    if samples:
        flow.extend(_sample_rows(samples, styles))
    else:
        flow.append(Paragraph("本批没有入库样本，无缩略图。", styles["body"]))

    flow.append(Paragraph("二、检测结论", styles["h2"]))
    flow.extend(_flow_lines(sections.get("一、检测结论", []), styles))

    flow.append(Paragraph("三、超标项", styles["h2"]))
    flow.extend(_failed_lines(artifact, styles))

    flow.append(Paragraph("四、其他检测结果", styles["h2"]))
    flow.append(_detail_table(samples, styles))

    flow.append(Paragraph("五、成因建议", styles["h2"]))
    flow.extend(_flow_lines(sections.get("五、成因建议", []), styles))

    broken = [sample for sample in samples if not sample.get("metrics")]
    if broken:
        flow.append(Paragraph("六、未参与判定的试样", styles["h2"]))
        for sample in broken:
            flow.append(Paragraph("• %s %s 测量失败（%s），未产生指标。" % (
                escape(str(sample.get("no", ""))), escape(str(sample.get("name", ""))),
                escape(narrative._status_text(sample.get("status") or ""))),
                styles["body"]))

    flow.append(Paragraph("七、批次趋势与知识条款", styles["h2"]))
    flow.extend(_flow_lines(sections.get("七、批次趋势与知识条款", []), styles))

    doc.build(flow, onFirstPage=on_page, onLaterPages=on_page)
    return out_path


def build_from_report(db, batch_id, out_dir, report_id=None):
    """从库里取最新报告 + 样本，产出 PDF。给 API 层复用。"""
    report = db.latest_report(batch_id)
    if report is None:
        return None
    artifact = json.loads(report["artifact_json"])
    # artifact_json 落盘时剥掉了 markdown（只留结构化数据），正文从报告行补回。
    artifact["markdown"] = report.get("markdown") or ""
    samples = db.list_samples(batch_id)
    batch = db.get_batch(batch_id) or {"id": batch_id}
    out = Path(out_dir) / ("report_batch_%s.pdf" % batch_id)
    return build_pdf(artifact, samples, batch, out,
                     report_id=report_id or report["id"])


def build_from_report_id(db, report_id, out_dir):
    """按报告 id 出 PDF（历史报告清单里点某一份，而不是该批最新一份）。"""
    report = db.get_report(report_id)
    if report is None:
        return None
    batch_id = report["batch_id"]
    artifact = json.loads(report["artifact_json"])
    artifact["markdown"] = report.get("markdown") or ""
    samples = db.list_samples(batch_id)
    batch = db.get_batch(batch_id) or {"id": batch_id}
    out = Path(out_dir) / ("report_batch_%s_%s.pdf" % (batch_id, report_id))
    return build_pdf(artifact, samples, batch, out, report_id=report["id"])


def build_single_pdf(artifact, record, sample, out_path, report_id=None):
    """单图报告 PDF：信息表 + 缩略图 + 指标对比表 + 异常项 + AI 建议。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _styles()
    font = _font()
    record_id = (record or {}).get("id", "")
    footer = "单图诊断报告 · 记录 #%s · 报告 %s" % (
        record_id, report_id if report_id is not None else "未入库")

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont(font, 7.5)
        canvas.setFillColor(colors.HexColor("#7b8496"))
        canvas.drawString(18 * mm, 10 * mm, footer)
        canvas.drawRightString(192 * mm, 10 * mm, "第 %d 页" % doc.page)
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(out_path), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=18 * mm,
        title="单图诊断报告", author="压接质量工作台")
    sections = _sections(artifact.get("markdown", ""))
    flow = [Paragraph("单图诊断报告", styles["title"]), Spacer(1, 2 * mm)]
    flow.append(_single_info_table(artifact, record, styles))
    flow.append(Spacer(1, 4 * mm))

    flow.append(Paragraph("一、图片信息", styles["h2"]))
    if sample:
        flow.extend(_sample_rows([sample], styles))
    else:
        flow.append(Paragraph("该记录没有保存原图。", styles["body"]))

    flow.append(Paragraph("二、检测指标与规格限值对比", styles["h2"]))
    flow.append(_detail_table([sample] if sample else [], styles))

    flow.append(Paragraph("三、异常项目", styles["h2"]))
    flow.extend(_failed_lines(artifact, styles))

    flow.append(Paragraph("四、AI 诊断建议", styles["h2"]))
    flow.extend(_flow_lines(sections.get("四、AI 诊断建议", []), styles))

    flow.append(Paragraph("五、工艺知识条款", styles["h2"]))
    flow.extend(_flow_lines(sections.get("五、工艺知识条款", []), styles))

    doc.build(flow, onFirstPage=on_page, onLaterPages=on_page)
    return out_path


def build_single_from_report(db, report_id, out_dir):
    """按单图报告 id 出 PDF。样本缩略图用记录里保存的原图。"""
    report = db.get_single_report(report_id)
    if report is None:
        return None
    artifact = json.loads(report["artifact_json"])
    artifact["markdown"] = report.get("markdown") or ""
    record = db.get_detection_record(report["record_id"]) or {}
    record_view = {
        "id": record.get("id"),
        "created_at": record.get("created_at") or "",
        "article": record.get("article") or "",
        "image_name": Path(record.get("image_path") or "").name,
        "human_result": record.get("human_result") or "",
        "algorithm_result": record.get("algorithm_result") or "",
    }
    sample = dict(artifact.get("sample") or {})
    sample["image_path"] = record.get("image_path") or ""
    out = Path(out_dir) / ("report_single_%s.pdf" % report_id)
    return build_single_pdf(artifact, record_view, sample, out,
                            report_id=report["id"])

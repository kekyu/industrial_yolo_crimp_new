# -*- coding: utf-8 -*-
"""CrimpVision 工作台后端(FastAPI)。

职责:
  - 启动时加载一次模型(常驻内存), 存 app.state.model
  - POST /api/analyze: 一条龙 推理+测量+画图(同步 def 端点, FastAPI 自动丢线程池, 不阻塞事件循环)
  - POST /api/remeasure: 编辑轮廓后重测(纯几何, 无推理, 不依赖模型)
  - GET /api/health: 模型就绪状态
  - 托管 workbench/frontend/dist(存在时), 演示一条命令

启动(必须在项目根目录, run_workbench.bat 已 cd):
  .venv\\Scripts\\python.exe -m uvicorn workbench.backend.app:app --port 8765
"""
import base64
import hashlib
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from workbench.backend import engine
from workbench.backend.ai import (ai_config, ai_report, evidence, judgment,
                                  llm, metrics, rulecard, second_opinion)
from workbench.backend.agent import assistant, ingest, store, trace

PROJECT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = PROJECT / 'models' / 'best.onnx'
DIST_DIR = PROJECT / 'workbench' / 'frontend' / 'dist'
MAX_UPLOAD_MB = 20
ALLOWED_EXTS = engine.ALLOWED_EXTS

log = logging.getLogger('workbench')


@asynccontextmanager
async def lifespan(app):
    if not MODEL_PATH.is_file():
        log.error('模型权重缺失: %s —— 先跑 _ssh_export_onnx.py 下载, 或手动放一个 .onnx 到此路径', MODEL_PATH)
        app.state.model = None
    else:
        try:
            from ultralytics import YOLO
            log.info('加载模型 %s(ONNX Runtime CPU)...', MODEL_PATH)
            app.state.model = YOLO(str(MODEL_PATH))
            log.info('模型就绪')
        except Exception:
            log.exception('模型加载失败')
            app.state.model = None
    # AI 问答 + 报告用的 SQLite（建表在 Store.__init__ 里自动完成）
    app.state.store = store.Store()
    log.info('AI 数据库就绪: %s', app.state.store.path)
    yield
    app.state.store.close()


app = FastAPI(title='CrimpVision 工作台', lifespan=lifespan)


@app.get('/api/health')
def health():
    if getattr(app.state, 'model', None) is None:
        return JSONResponse({'status': 'model_not_ready'}, status_code=503)
    return {'status': 'ok'}


def _read_valid_image(file):
    """上传校验(analyze/remeasure 共用): 扩展名 → 大小 → cv2 内容。返回图片 bytes。

    内容校验挡住改扩展名伪装的非图片文件。
    不用 PIL.Image.open: ultralytics 会 monkey-patch 它, 打开失败时触发
    pi-heif 的 pip AutoUpdate, 断网环境会卡住请求; cv2.imdecode 与下游
    ultralytics 实际解码器一致, 垃圾字节直接返回 None, 无网络副作用。
    """
    ext = Path(file.filename or '').suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(400, f'不支持的文件类型 {ext}, 请上传 jpg/png/bmp')
    content = file.file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f'文件超过 {MAX_UPLOAD_MB}MB 上限')
    if cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR) is None:
        raise HTTPException(400, '文件内容不是有效图片, 请上传 jpg/png/bmp 图片')
    return content


def _parse_poly(value, label):
    """表单字符串 → (N,2) 浮点数组; 空串 → None。解析失败/点数 <3 → 400。"""
    if value is None or str(value).strip() == '':
        return None
    try:
        pts = json.loads(value)
        poly = np.asarray([[float(x), float(y)] for x, y in pts], dtype=float)
    except (ValueError, TypeError):
        raise HTTPException(400, '轮廓数据无效: 应为 [[x,y],...] 数字点数组')
    if poly.ndim != 2 or len(poly) < 3:
        raise HTTPException(400, f'{label}至少 3 个点')
    return poly


def _limits_for_article(article):
    """该型号的限值文件（无型号回退全局限值）；文件损坏按"无限值"处理，不炸请求。"""
    path = rulecard.limits_file_for(article) or ai_config.LIMITS_PATH
    try:
        return metrics.load_limits(path)
    except Exception:
        log.exception('限值文件读取失败, 本次长度项不判定: %s', path)
        return None


def _judge_measures(measures, article, status='ok'):
    """服务端按型号限值给引擎 measures 行补 pass/limit/kind/dev/rule 判定字段。

    判定只在服务端做，前端只负责展示 ✔/✗（B4 红线：AI 二诊也不能改这些字段）。
    返回 (info, limits, structured)；measures 行被原地补字段。
    structured 是结构化判定卡（verdict/risk_level/evidence_status/conflict/
    limitations），LLM 只能解释它，不得改写。
    """
    sample = metrics.from_measures(measures, '_', status=status)
    limits = _limits_for_article(article)
    unit = metrics.unit_of([sample])
    info = metrics.apply_limits([sample], limits, unit)
    judged = {m['name']: m for m in sample['metrics']}
    for row in measures:
        hit = judged.get(metrics.WB_NAME_MAP.get(row['name'], row['name']))
        if hit:
            row['pass'] = hit['pass']
            for key in ('limit', 'kind', 'dev', 'rule'):
                if hit.get(key) is not None:
                    row[key] = hit[key]
    structured = judgment.build_judgment(
        sample, info, limits=limits, status=status, article=article,
        model_ready=getattr(app.state, 'model', None) is not None)
    return info, limits, structured


def _attach_evidence(res, article='', limits=None):
    """给检测结果挂 E1–E5 证据卡，并用真实证据状态刷新判定卡。

    判定卡先出结论，证据卡再补"哪几路证据用到了"。E1 的立场跟随 verdict：
    判 NG 时当前检测证据是"反对合格"的那一方，判 OK 时是支持方。
    证据构建失败不影响检测结果本身，只记日志。
    """
    try:
        verdict = (res.get('structured_judgment') or {}).get('verdict')
        cards = evidence.build_evidence(
            res, article=article, limits=limits,
            limits_path=evidence.limits_path_for(article),
            model_path=MODEL_PATH,
            model_ready=getattr(app.state, 'model', None) is not None,
            store=getattr(app.state, 'store', None),
            verdict=verdict)
        res['evidence'] = cards
        if res.get('structured_judgment'):
            res['structured_judgment']['evidence_status'] = \
                evidence.status_map(cards)
    except Exception:
        log.exception('证据卡构建失败，本次只返回判定卡')


def _record_trace(res, article=''):
    """落盘追溯并回填 run_id；失败只记日志，不影响检测结果。"""
    try:
        record = trace.build_trace(res, article=article, model_path=MODEL_PATH)
        trace.save_trace(record)
        res['run_id'] = record['run_id']
        res['condition_fingerprint'] = record['condition_fingerprint']
    except Exception:
        log.exception('追溯落盘失败，本次仍返回检测结果')


def _image_hash(content):
    """原图字节指纹（SHA-256 hex）。同一张图改名/换批次再传, 指纹不变——
    这就是"再次上传复用上次编辑轮廓"的匹配键。"""
    return hashlib.sha256(content).hexdigest()


@app.post('/api/analyze')
def analyze(file: UploadFile = File(...), imgsz: int = Form(640),
            article: str = Form('')):
    if getattr(app.state, 'model', None) is None:
        raise HTTPException(503, '模型未就绪: models/best.onnx 不存在或加载失败')
    content = _read_valid_image(file)
    image_hash = _image_hash(content)
    # 同图复用：先按指纹查"上次编辑保存过的轮廓", 命中就纯几何重测、跳过 YOLO,
    # 出来的轮廓和数值就是用户上次编辑完的样子。查不到/查失败才走正常推理。
    res = None
    reused = None
    try:
        edited = _store().find_edited_sample_by_hash(image_hash)
    except Exception:
        log.exception('查询复用轮廓失败, 本次走正常推理')
        edited = None
    if edited and edited.get('outer'):
        try:
            outer_poly = np.asarray(edited['outer'], dtype=float)
            inner_pts = edited.get('inner')
            inner_poly = (np.asarray(inner_pts, dtype=float)
                          if inner_pts else None)
            res = engine.remeasure(outer_poly, inner_poly, content,
                                   file.filename)
            reused = {'from_batch': edited.get('batch_name', ''),
                      'sample': edited.get('name', '')}
            log.info('同图复用已编辑轮廓 hash=%s 来源批次=%s 样本=%s',
                     image_hash[:12], reused['from_batch'], reused['sample'])
        except Exception:
            log.exception('复用轮廓重测失败, 回退正常推理')
            res = None
    if res is None:
        try:
            res = engine.analyze_file(app.state.model, content, file.filename,
                                      imgsz)
        except Exception:
            log.exception('analyze 未预期异常')
            raise HTTPException(500, '分析失败, 请查看后端窗口日志')
    res['image_hash'] = image_hash
    res['reused'] = reused
    _limits = None
    if res.get('measures'):
        info, _limits, structured = _judge_measures(
            res['measures'], article,
            'ok_no_strands' if res['status'] == 'partial' else res['status'])
        res['judgment'] = info
        res['structured_judgment'] = structured
    else:
        res['judgment'] = None
        res['structured_judgment'] = None
    _attach_evidence(res, article, _limits)
    _record_trace(res, article)
    return res


@app.get('/api/features')
def features():
    """前端功能开关：外部视觉二诊需服务端 + 手动两层开关，这里报服务端这层。"""
    return {'vlm_second_opinion': ai_config.VLM_SECOND_OPINION_ENABLED}


@app.post('/api/second-opinion')
def second_opinion_endpoint(file: UploadFile | None = File(None),
                            measures: str = Form(...),
                            status: str = Form('ok'),
                            article: str = Form(''),
                            outer: str = Form(''),
                            inner: str = Form(''),
                            use_vlm: str = Form('')):
    """B4 复核二诊。永远先返回本地规则意见（不联网）；use_vlm 打开且服务端
    开关启用时，再附一份外部视觉模型意见。AI 意见只展示，不回写 Pass/Fail。"""
    try:
        rows = json.loads(measures)
        if not isinstance(rows, list):
            raise ValueError
    except (ValueError, TypeError):
        raise HTTPException(400, 'measures 必须是 JSON 数组')
    # 只信几何事实：客户端回传的 pass 一律丢弃，服务端按型号限值重判
    clean = []
    for m in rows:
        if not isinstance(m, dict) or not str(m.get('name', '')).strip():
            raise HTTPException(400, 'measures 每项必须含 name')
        clean.append({'name': m['name'], 'value': m.get('value'),
                      'unit': m.get('unit'), 'line': m.get('line')})
    sample = metrics.from_measures(clean, '_', status=status)
    limits = _limits_for_article(article)
    unit = metrics.unit_of([sample])
    info = metrics.apply_limits([sample], limits, unit)
    local = second_opinion.local_opinion(sample, info, limits, status=status)

    vlm_res, vlm_error = None, None
    want_vlm = str(use_vlm).strip().lower() in ('1', 'true', 'yes', 'on')
    if want_vlm:
        if file is None:
            vlm_error = {'reason': 'no_image',
                         'detail': '外部视觉二诊需要随请求上传当前图片'}
        else:
            try:
                image_bytes = _read_valid_image(file)
                try:
                    outer_pts = json.loads(outer) if outer else None
                    inner_pts = json.loads(inner) if inner else None
                except (ValueError, TypeError):
                    outer_pts, inner_pts = None, None
                # 脱敏重绘（无文字/无文件名/剥 EXIF/限长边）→ VLM
                review_jpeg = second_opinion.render_review_image(
                    image_bytes, outer_pts, inner_pts, clean)
                vlm_res = second_opinion.vlm_opinion(
                    review_jpeg, sample, info, limits=limits)
            except HTTPException:
                raise
            except (second_opinion.SecondOpinionError, llm.LLMError) as exc:
                vlm_error = {'reason': getattr(exc, 'reason',
                                               type(exc).__name__),
                             'detail': str(getattr(exc, 'detail', ''))[:300]}
            except Exception:
                log.exception('VLM 二诊失败')
                vlm_error = {'reason': 'unexpected',
                             'detail': '视觉二诊异常, 请查看后端窗口日志'}
    return {'local': local, 'vlm': vlm_res, 'vlm_error': vlm_error}


@app.post('/api/remeasure')
def remeasure(file: UploadFile = File(...), outer: str = Form(...),
              inner: str = Form(''), article: str = Form('')):
    """编辑轮廓后重测: 纯几何, 无推理, 因此无 503 门禁。
    outer/inner 为点列表 JSON 字符串(inner 空串表示无内轮廓)。
    article 为当前型号(可选), 用于按该型号限值给每项补 ✔/✗ 判定。"""
    content = _read_valid_image(file)
    outer_poly = _parse_poly(outer, '外轮廓')
    if outer_poly is None:
        raise HTTPException(400, '外轮廓至少 3 个点')
    inner_poly = _parse_poly(inner, '内轮廓')
    try:
        res = engine.remeasure(outer_poly, inner_poly, content, file.filename)
    except Exception:
        log.exception('remeasure 未预期异常')
        raise HTTPException(500, '重测失败, 请查看后端窗口日志')
    res['image_hash'] = _image_hash(content)
    res['reused'] = None
    _limits = None
    if res.get('measures'):
        info, _limits, structured = _judge_measures(
            res['measures'], article,
            'ok_no_strands' if res['status'] == 'partial' else res['status'])
        res['judgment'] = info
        res['structured_judgment'] = structured
    else:
        res['judgment'] = None
        res['structured_judgment'] = None
    _attach_evidence(res, article, _limits)
    _record_trace(res, article)
    return res


@app.get('/api/traces')
def traces(limit: int = 20):
    """最近检测追溯摘要（run_id / 结论 / 版本），供追溯列表使用。"""
    return {'traces': trace.list_traces(limit)}


@app.get('/api/trace/{run_id}')
def trace_detail(run_id: str):
    """按 run_id 回放一次检测：固定输入、E1–E5、判定卡、四视图。"""
    record = trace.load_trace(run_id)
    if record is None:
        raise HTTPException(404, '追溯记录不存在')
    return record


# ---- 批量检测: 选文件夹 → 后台线程逐张 analyze → 结果图 + 汇总 CSV 落新文件夹 ----

_BATCHES = {}            # batch_id -> {total, done, finished, current, output_dir, csv_path, ...}
_batch_lock = threading.Lock()
# 长度项按每张图独立的 BT(base thickness=0.20mm)标定输出 mm;
# bt_px/mm_per_pixel 留痕, 标定失败(如无内轮廓)时 mm 列留空、只保留 status。
BATCH_CSV_HEADER = ['sample', 'ch_mm', 'cw_mm', 'aw_deg', 'la_mm',
                    'bt_mm', 'bt_px', 'mm_per_pixel', 'status']


def _batch_worker(batch_id, files, out_dir, csv_path, model, imgsz, batch_name,
                  article=''):
    """逐张 engine.analyze_file: 结果图(ok/partial 为 PNG, 其余为原图)写入输出文件夹,
    汇总 CSV 一行一图; 单张异常记 status=error 继续, 不中断整批。
    跑完后自动把所有成功样本一次性 ingest 入库为一个 DB 批次,
    把返回的 db_batch_id 写进 _BATCHES[batch_id] 供前端"一键生成 AI 文档"。
    每张图的 outer/inner 点集 + 原图路径也收集进 _BATCHES['samples'],
    供前端"逐张复核"时按需调出重测——不在内存里存原图 bytes, 按需读文件。
    article 非空时判定用该型号的限值文件(limits_<型号>.json), 否则用全局限值。
    """
    limits_path = rulecard.limits_file_for(article) or ai_config.LIMITS_PATH
    # 型号卡片上的基材厚度(若有) → 本批每张图 BT 标定锚点; 缺省 0.20mm
    base_mm = None
    try:
        base_mm = (metrics.load_limits(limits_path) or {}).get('base_thickness_mm')
    except Exception:
        log.warning('读取 base_thickness_mm 失败, 用默认 0.20mm: %s', limits_path)
    rows = []
    samples_for_db = []   # [{sample, measures, status}] 留作一次性入库
    samples_meta = []     # [{sample, file_path, outer, inner, status, measures}]
    for f in files:
        with _batch_lock:
            _BATCHES[batch_id]['current'] = f.name
        try:
            file_bytes = f.read_bytes()
            file_hash = _image_hash(file_bytes)
            # 批量场景同样支持同图复用：跑批前若该图已在库里被人工编辑过,
            # 直接用编辑后的轮廓重测, 不再让 YOLO 出初始轮廓
            edited = None
            try:
                edited = _store().find_edited_sample_by_hash(file_hash)
            except Exception:
                log.exception('batch 查询复用轮廓失败: %s', f.name)
            if edited and edited.get('outer'):
                outer_poly = np.asarray(edited['outer'], dtype=float)
                inner_pts = edited.get('inner')
                inner_poly = (np.asarray(inner_pts, dtype=float)
                              if inner_pts else None)
                res = engine.remeasure(outer_poly, inner_poly, file_bytes,
                                       f.name, base_thickness_mm=base_mm)
                res['reused'] = {'from_batch': edited.get('batch_name', ''),
                                 'sample': edited.get('name', '')}
                log.info('batch 同图复用已编辑轮廓: %s ← 批次 %s',
                         f.name, res['reused']['from_batch'])
            else:
                res = engine.analyze_file(model, file_bytes, f.name, imgsz,
                                          base_thickness_mm=base_mm)
            res['image_hash'] = file_hash
            uri = res['image']
            mime = uri.split(';', 1)[0].rsplit('/', 1)[-1]      # png / jpeg
            ext = 'jpg' if mime == 'jpeg' else mime
            (out_dir / f'{f.stem}.{ext}').write_bytes(
                base64.b64decode(uri.split(',', 1)[1]))
            # labels: 成功检测(outer 不为 None)才写 YOLO seg txt 到 out_dir/labels/,
            # 供回流训练。失败独立 try/except, 不影响 PNG/CSV/入库
            if res['outer'] is not None:
                try:
                    engine.write_yolo_seg_labels(out_dir, f.stem,
                                                 res['outer'], res['inner'],
                                                 file_bytes)
                except Exception:
                    log.exception('batch %s 写 labels 失败 sample=%s',
                                  batch_id, f.name)
            m = {x['name']: x for x in res['measures']}
            cal = res.get('calibration')
            val = lambda n: '' if (m.get(n) is None or m[n]['value'] is None) else m[n]['value']
            # 长度列只在本图 BT 标定成功(单位 mm)时填, 标定降级像素时留空,
            # 避免把 px 数字写进 mm 列表头; αw 是角度不受影响。
            mm_val = lambda n: (m[n]['value'] if cal and m.get(n) is not None
                                and m[n].get('unit') == 'mm'
                                and m[n]['value'] is not None else '')
            status = 'ok_no_strands' if res['status'] == 'partial' else res['status']
            rows.append([res['sample'], mm_val('Ch'), mm_val('Cw'), val('αw'),
                         mm_val('La'), mm_val('Bt'),
                         cal['bt_px'] if cal else '',
                         cal['mm_per_pixel'] if cal else '', status])
            samples_meta.append({
                'sample': res['sample'], 'file_path': str(f),
                'outer': res['outer'], 'inner': res['inner'],
                'status': res['status'], 'measures': res['measures'],
            })
            # 收集入库样本（只收成功的，error 不入库）
            # 多带 outer/inner/file_path, 让 ingest 把点集+原图路径持久化进 db,
            # 后端重启后还能从 db 捞出来复核改轮廓
            samples_for_db.append({
                'sample': res['sample'],
                'measures': res['measures'],
                'status': res['status'],
                'outer': res['outer'],
                'inner': res['inner'],
                'file_path': str(f),
                'image_hash': file_hash,
            })
        except Exception:
            log.exception('batch 单图失败: %s', f.name)
            rows.append([f.stem, '', '', '', '', '', '', '', 'error'])
            samples_meta.append({
                'sample': f.stem, 'file_path': str(f),
                'outer': None, 'inner': None,
                'status': 'error', 'measures': [],
            })
        with _batch_lock:
            _BATCHES[batch_id]['done'] += 1
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as fh:
        fh.write(','.join(BATCH_CSV_HEADER) + '\r\n')
        fh.write('\r\n'.join(','.join(str(c) for c in r) for r in rows))
    # 全部跑完后一次性入库为一个 DB 批次（prune_samples 会按本次列表去重,
    # 所以必须一次性传全部样本，不能逐张调）
    # 同时把 out_dir 写进 batches.results_dir, 复核改轮廓保存时按它回写 PNG + labels
    db_batch_id = None
    db_error = ''
    if samples_for_db:
        try:
            # from_measures 只产 {sample,status,metrics}; 把 outer/inner/file_path
            # 注回每条 sample, _ingest_core 会把它们写进 outer_json/inner_json/image_path
            samples = []
            for s in samples_for_db:
                sample = metrics.from_measures(s['measures'], s['sample'],
                                               status=s['status'])
                sample['outer'] = s.get('outer')
                sample['inner'] = s.get('inner')
                sample['file_path'] = s.get('file_path', '')
                sample['image_hash'] = s.get('image_hash', '')
                samples.append(sample)
            summary = ingest.ingest_from_samples(_store(), samples,
                                                  batch_name=batch_name,
                                                  limits_path=limits_path,
                                                  results_dir=str(out_dir),
                                                  article=article)
            db_batch_id = summary['batch_id']
            log.info('batch %s 自动入库 %d 样本 → DB 批次 %s (results_dir=%s)',
                     batch_id, len(samples), db_batch_id, out_dir)
        except Exception as exc:
            # 失败要可见：把简短原因回传前端，避免默默留 None 让用户摸不着头脑
            db_error = '%s: %s' % (type(exc).__name__, exc)
            log.exception('batch %s 自动入库失败(不影响 CSV/图): %s', batch_id, db_error)
    with _batch_lock:
        _BATCHES[batch_id]['finished'] = True
        _BATCHES[batch_id]['current'] = ''
        _BATCHES[batch_id]['db_batch_id'] = db_batch_id
        _BATCHES[batch_id]['db_error'] = db_error
        _BATCHES[batch_id]['samples'] = samples_meta


# ---- 规格书 Rule Card（B3 → A3）: 上传规格书图片 → Qwen 提取 → 卡 + 限值 ----

def _rulecard_http_status(reason):
    """RulecardError/LLMError 原因码 → HTTP 状态。"""
    if reason == 'no_api_key':
        return 503
    if reason.startswith('http_') or reason in ('network', 'timeout',
                                                'bad_response_json',
                                                'bad_response_shape'):
        return 502
    return 400


@app.get('/api/rulecards')
def list_rulecards():
    """已有 Rule Card 清单：[{article, card_path, limits_ready}]。"""
    return {'cards': rulecard.list_cards()}


@app.post('/api/rulecard')
def upload_rulecard(file: UploadFile = File(...), article: str = Form('')):
    """上传规格书图片 → Qwen 视觉提取 → 存 Rule Card + 生成该型号限值文件。

    article 非空时覆盖识别出的型号（识别不可靠时的人工兜底）。
    每个品一张卡：新增型号 = 再传一张它的规格书，不改任何代码。
    """
    content = _read_valid_image(file)
    mime = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png',
            '.bmp': 'image/bmp'}.get(Path(file.filename or '').suffix.lower(),
                                     'image/jpeg')
    data_uri = 'data:%s;base64,%s' % (mime, base64.b64encode(content).decode())
    try:
        card = rulecard.extract_rulecard(data_uri, article_override=article)
        saved = rulecard.save_card(card)
    except (rulecard.RulecardError, llm.LLMError) as exc:
        reason = getattr(exc, 'reason', 'unknown')
        detail = getattr(exc, 'detail', '') or reason
        log.warning('rulecard 提取失败 reason=%s detail=%s', reason, detail)
        raise HTTPException(_rulecard_http_status(reason),
                            f'规格书识别失败: {detail}')
    log.info('rulecard 入库: %s → %s', saved['article'], saved['limits_path'])
    return saved


@app.post('/api/batch')
def batch_start(payload: dict = Body(...)):
    """批量检测: 校验文件夹 → 建输出文件夹 → 后台线程跑批, 立即返回 batch_id。
    前端用 GET /api/batch/{batch_id} 轮询进度。"""
    if getattr(app.state, 'model', None) is None:
        raise HTTPException(503, '模型未就绪: models/best.onnx 不存在或加载失败')
    folder = Path(str(payload.get('folder', ''))).expanduser()
    if not folder.is_dir():
        raise HTTPException(400, f'文件夹不存在: {folder}')
    imgsz = int(payload.get('imgsz', 640))
    files = sorted(f for f in folder.iterdir()
                   if f.is_file() and f.suffix.lower() in ALLOWED_EXTS)
    if not files:
        raise HTTPException(400, f'文件夹里没有 jpg/png/bmp 图片: {folder}')
    out_dir = folder.parent / f'{folder.name}_result_{time.strftime("%m%d_%H%M%S")}'
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / f'{folder.name}_measure.csv'
    batch_id = uuid.uuid4().hex
    batch_name = payload.get('batch_name') or f'{folder.name} {time.strftime("%m-%d %H:%M:%S")}'
    # 端子型号: 非空时判定用该型号的限值文件, 并写进 batches.article
    article = rulecard.sanitize_article(payload.get('article') or '')
    with _batch_lock:
        _BATCHES[batch_id] = {
            'batch_id': batch_id, 'folder': str(folder), 'output_dir': str(out_dir),
            'csv_path': str(csv_path), 'total': len(files), 'done': 0,
            'finished': False, 'current': '', 'batch_name': batch_name,
            'article': article,
            'db_batch_id': None, 'db_error': '', 'samples': [],
        }
    threading.Thread(target=_batch_worker, daemon=True,
                     args=(batch_id, files, out_dir, csv_path,
                           app.state.model, imgsz, batch_name, article)).start()
    log.info('batch %s 开始: %s 共 %d 张 → %s (article=%s)',
             batch_id, folder, len(files), out_dir, article or '-')
    return {'batch_id': batch_id, 'total': len(files),
            'output_dir': str(out_dir), 'batch_name': batch_name,
            'article': article}


@app.get('/api/batch/{batch_id}')
def batch_status(batch_id: str):
    with _batch_lock:
        b = _BATCHES.get(batch_id)
        if b is None:
            raise HTTPException(404, '批量任务不存在(服务重启后任务状态会清空)')
        return dict(b)


@app.get('/api/batch/{batch_id}/sample/{sample_name}')
def batch_sample_detail(batch_id: str, sample_name: str):
    """逐张复核时调: 返回某张图的原图 data URI + 当时检出的 outer/inner + measures。
    前端拿到后灌进 result/editOuter/editInner/origFile, 复用现有轮廓编辑器改,
    改完走 /api/remeasure 重测, 再走 /api/ingest 把新指标写回该 batch 的同 sample。
    服务重启后 _BATCHES 清空, 该接口返 404; 持久态复核走 /api/batches/{db_id}/...
    """
    with _batch_lock:
        b = _BATCHES.get(batch_id)
        if b is None:
            raise HTTPException(404, '批量任务不存在(服务重启后任务状态会清空)')
        target = next((s for s in (b.get('samples') or [])
                       if s['sample'] == sample_name), None)
        if target is None:
            raise HTTPException(404, f'批次内找不到样本: {sample_name}')
        target = dict(target)     # 拷一份出锁, 避免读文件时仍持锁
    return {
        'sample': target['sample'],
        'image': _image_data_uri(target['file_path']),
        'outer': target['outer'], 'inner': target['inner'],
        'measures': target['measures'], 'status': target['status'],
    }


# db 指标名 → 工作台显示名, 反查后前端 NAME_TEXT 才能命中
_DB_NAME_TO_WB = {'CH': 'Ch', 'CWM': 'Cw', 'AW': 'αw', 'LA': 'La', 'BT': 'Bt'}


def _image_data_uri(file_path):
    """把磁盘上的原图读成 data URI 供前端 <img> 直接显。文件不在了抛 404。"""
    p = Path(file_path)
    if not p.is_file():
        raise HTTPException(404, f'原图文件已移走或删除: {p}')
    ext = p.suffix.lower().lstrip('.')
    mime = {'jpg': 'jpeg', 'jpeg': 'jpeg', 'png': 'png',
            'bmp': 'bmp'}.get(ext, 'jpeg')
    return ('data:image/%s;base64,' % mime +
            base64.b64encode(p.read_bytes()).decode('ascii'))


@app.get('/api/batches/{batch_id}/samples')
def db_batch_samples(batch_id: int):
    """持久态复核: 列出该 DB 批次所有样本(含 outer 是否存在), 供前端复核列表。
    后端重启后 _BATCHES 没了, 走这个接口从 db 捞, 永久可复核。
    """
    db = _store()
    if db.get_batch(batch_id) is None:
        raise HTTPException(404, f'批次 {batch_id} 不存在')
    rows = []
    for s in db.list_samples(batch_id):
        rows.append({
            'sample': s['name'], 'status': s['status'],
            'outer': s.get('outer'),     # None=无轮廓, 非空=有, 前端据此判可否编辑
        })
    return {'batch_id': batch_id, 'samples': rows}


@app.get('/api/batches/{batch_id}/sample/{sample_name}')
def db_batch_sample_detail(batch_id: int, sample_name: str):
    """持久态复核: 返回某张图的原图 data URI + db 里存的 outer/inner + measures。
    db 指标名(CH/CWM/...)反查回工作台名(Ch/Cw/...), 让前端 NAME_TEXT/导出 CSV 对得上。
    """
    db = _store()
    sample = db.find_sample(batch_id, sample_name)
    if sample is None:
        raise HTTPException(404, f'批次 {batch_id} 内找不到样本: {sample_name}')
    measures = [{
        'name': _DB_NAME_TO_WB.get(m['name'], m['name']),
        'value': m['value'], 'unit': m.get('unit', ''),
        'pass': m.get('pass', 'unknown'),
    } for m in sample.get('metrics', [])]
    return {
        'sample': sample['name'], 'image': _image_data_uri(sample['image_path']),
        'outer': sample.get('outer'), 'inner': sample.get('inner'),
        'measures': measures, 'status': sample.get('status', ''),
        'file_path': sample.get('image_path', ''),
    }


# ---------------- AI 报告 + 问答 ----------------


def _store():
    return app.state.store


@app.post('/api/ingest')
def ingest_sample(payload: dict = Body(...)):
    """把一张图的测量结果入库为一个样本（挂到指定或新建的批次下）。

    body: {sample, measures: [{name,value,unit,pass}], status,
           batch_name?, batch_id?, outer?, inner?, file_path?}
    outer/inner 是点列表 [[x,y],...]；复核改轮廓后保存时带, 会把新轮廓
    覆盖写进 db, 下次从 db 复核就能拿到改后的轮廓。
    返回 {batch_id, batch_name, sample_count}。
    """
    sample_name = str(payload.get('sample', '')).strip()
    if not sample_name:
        raise HTTPException(400, '缺少 sample 字段')
    measures = payload.get('measures') or []
    if not isinstance(measures, list):
        raise HTTPException(400, 'measures 必须是数组')
    # B4 红线：单图展示用的 ✔/✗ 是按当次型号在服务端判的，入库不信客户端
    # 回传的 pass（批次限值/单位口径可能不同）；报告生成时会按批次限值重判。
    for m in measures:
        if isinstance(m, dict):
            m.pop('pass', None)
    status = str(payload.get('status', 'ok'))
    sample = metrics.from_measures(measures, sample_name, status=status)
    if not sample['metrics']:
        raise HTTPException(400, '没有可入库的测量指标（全部 value 为空）')
    # 复核改轮廓后保存时带 outer/inner/file_path, 透传给 _ingest_core 写库
    sample['outer'] = payload.get('outer')
    sample['inner'] = payload.get('inner')
    sample['file_path'] = str(payload.get('file_path') or '')
    # 图片指纹：随 analyze/remeasure 响应下发, 保存时原样回传,
    # 以后同一张图再上传就按它找到这次编辑的轮廓复用
    sample['image_hash'] = str(payload.get('image_hash') or '')

    batch_name = payload.get('batch_name')
    batch_id = payload.get('batch_id')
    db = _store()
    # 指定了 batch_id 就追加到该批次；否则用 batch_name 建/找批次
    # 同时取 results_dir: 批量检测入库时写进 db 的批量结果文件夹路径,
    # 复核改轮廓保存时按它回写磁盘 PNG + labels(无磁盘同步需求时为空串)
    results_dir = ''
    if batch_id is not None:
        row = db.get_batch(int(batch_id))
        if row is None:
            raise HTTPException(404, f'批次 {batch_id} 不存在')
        name = row['name']
        results_dir = row.get('results_dir') or ''
        # 没传 file_path 时保留 db 已有的 image_path, 避免复核改轮廓保存
        # 把原图路径清空导致以后复核读不到图
        if not sample['file_path']:
            existing = db.find_sample(int(batch_id), sample_name)
            if existing and existing.get('image_path'):
                sample['file_path'] = existing['image_path']
    else:
        name = batch_name or time.strftime('%Y-%m-%d %H:%M:%S')
    # 磁盘同步: 批量结果文件夹还在 + 改了轮廓(outer 是列表) + 原图在
    # → 重画 PNG + 重写 labels .txt, 让结果文件夹里的图和 labels 跟着复核更新
    synced_png = ''
    synced_labels = ''
    if results_dir and isinstance(sample.get('outer'), list) and sample['file_path']:
        try:
            synced_png, synced_labels = engine.sync_review_to_disk(
                results_dir, sample_name, sample['outer'],
                sample.get('inner'), sample['file_path'])
            log.info('复核同步磁盘 sample=%s → png=%s labels=%s',
                     sample_name, synced_png, synced_labels)
        except Exception:
            # 同步失败不阻塞入库, 只记日志(用户 db 还是新的, 盘上还是旧的)
            log.exception('复核同步磁盘失败 sample=%s', sample_name)
    summary = ingest.ingest_from_samples(db, [sample], batch_name=name,
                                          results_dir=results_dir)
    return {'batch_id': summary['batch_id'], 'batch_name': summary['batch_name'],
            'sample_count': summary['samples'],
            'synced_png': synced_png, 'synced_labels': synced_labels}


# ---------- 检测记录（B4 人工确认闭环） ----------

def _parse_measures_form(measures):
    """measures 表单字段 → 只含几何事实的干净行（name/value/unit/line）。
    客户端回传的 pass 等判定字段一律不进——判定只在服务端做。"""
    try:
        rows = json.loads(measures)
        if not isinstance(rows, list) or not rows:
            raise ValueError
    except (ValueError, TypeError):
        raise HTTPException(400, 'measures 必须是非空 JSON 数组')
    clean = []
    for m in rows:
        if not isinstance(m, dict) or not str(m.get('name', '')).strip():
            raise HTTPException(400, 'measures 每项必须含 name')
        clean.append({'name': m['name'], 'value': m.get('value'),
                      'unit': m.get('unit'), 'line': m.get('line')})
    return clean


def _algorithm_result(measures, article, status):
    """服务端按型号限值重判，给出算法结论 ok/ng/unknown。

    人工确认入库时调用：algorithm_result 由服务端说了算，客户端声称的
    pass 不作数（与 /api/second-opinion、/api/ingest 同一条红线）。
    """
    _info, _limits, _structured = _judge_measures(measures, article, status)
    passes = [m.get('pass') for m in measures]
    if any(p == 'fail' for p in passes):
        return 'ng'
    if any(p == 'pass' for p in passes):
        return 'ok'
    return 'unknown'


@app.post('/api/detection-records')
def create_detection_record(file: UploadFile = File(...),
                            measures: str = Form(...),
                            article: str = Form(''),
                            status: str = Form('ok'),
                            ai_opinion: str = Form(''),
                            human_result: str = Form(...)):
    """人工确认入库：算法结果 + AI 意见 + 人工最终判定同一行留档。

    图片存 data/images/<id><ext>（库里只记路径，图不进库）。
    human_result 只接受 ok/ng；ai_opinion 必须合法 JSON，仅留档不生效。
    """
    human = human_result.strip().lower()
    if human not in ('ok', 'ng'):
        raise HTTPException(400, 'human_result 只接受 ok/ng')
    clean = _parse_measures_form(measures)
    algo = _algorithm_result(clean, article, status)
    if ai_opinion:
        try:
            json.loads(ai_opinion)
        except (ValueError, TypeError):
            raise HTTPException(400, 'ai_opinion 必须是 JSON 文本')
    content = _read_valid_image(file)
    db = _store()
    record_id = db.add_detection_record(
        article=article, batch_id=None, measures=clean,
        algorithm_result=algo, ai_opinion=ai_opinion, human_result=human)
    ext = Path(file.filename or '').suffix.lower()
    if ext not in ALLOWED_EXTS:
        ext = '.jpg'
    image_path = db.images_dir / ('%d%s' % (record_id, ext))
    image_path.write_bytes(content)
    db.set_detection_image(record_id, str(image_path))
    return {'id': record_id, 'algorithm_result': algo, 'human_result': human}


@app.get('/api/detection-records')
def list_detection_records(limit: int = 50):
    """历史确认记录（新的在前），mismatch 标记算法与人工不一致的行。"""
    limit = max(1, min(limit, 200))
    db = _store()
    return {'records': db.list_detection_records(limit),
            'stats': db.detection_stats()}


@app.get('/api/detection-records/{record_id}')
def detection_record_detail(record_id: int):
    """单条确认记录详情：全量测量行 + 当时的 AI 意见（供历史面板回看）。"""
    rec = _store().get_detection_record(record_id)
    if rec is None:
        raise HTTPException(404, '记录不存在')
    try:
        rec['measures'] = json.loads(rec.pop('measures_json') or '[]')
    except (ValueError, TypeError):
        rec['measures'] = []
    try:
        rec['ai_opinion_obj'] = json.loads(rec.get('ai_opinion') or 'null')
    except (ValueError, TypeError):
        rec['ai_opinion_obj'] = None
    rec['has_image'] = bool(rec.pop('image_path', ''))
    rec['mismatch'] = (rec['algorithm_result'] in ('ok', 'ng')
                       and rec['algorithm_result'] != rec['human_result'])
    return rec


@app.get('/api/detection-records/{record_id}/image')
def detection_record_image(record_id: int):
    rec = _store().get_detection_record(record_id)
    if rec is None or not rec.get('image_path'):
        raise HTTPException(404, '记录或图片不存在')
    path = Path(rec['image_path'])
    if not path.is_file():
        raise HTTPException(404, '图片文件已丢失')
    return FileResponse(path)


@app.get('/api/batches')
def list_batches():
    """列出所有批次（带样本数）。"""
    db = _store()
    counts = db.sample_counts()
    rows = []
    for b in db.list_batches():
        rows.append({'id': b['id'], 'name': b['name'], 'created_at': b['created_at'],
                     'unit': b['unit'], 'article': b.get('article') or '',
                     'sample_count': counts.get(b['id'], 0)})
    return {'batches': rows}


@app.delete('/api/batches/{batch_id}')
def delete_batch(batch_id: int):
    """删一个批次：schema 里 samples/metrics/reports 都建了 ON DELETE CASCADE,
    所以只删 batches 一行,下属样本/指标/报告会跟着消失,不留孤儿数据。
    """
    db = _store()
    affected = db.delete_batch(int(batch_id))
    if affected == 0:
        raise HTTPException(404, f'批次 {batch_id} 不存在')
    log.info('删除批次 %s（含级联样本/指标/报告）', batch_id)
    return {'deleted': int(batch_id), 'rows': affected}


@app.get('/api/stats/dashboard')
def stats_dashboard():
    """数据面板聚合接口：一次拿回今日/累计/OKNG/缺陷/趋势/AI意见/批次统计。

    全部来自 detection_records + batches/samples, 无外部依赖。
    """
    db = _store()
    return {
        'today_count': db.detection_today_count(),
        'stats': db.detection_stats(),
        'metric_fails': db.detection_metric_fails(),
        'trend': db.detection_trend(50),
        'ai_verdicts': db.detection_ai_verdicts(),
        'batches': db.batch_stats(20),
    }


def _recalibrate_core(db, batch_id):
    """用 db 里存的 outer/inner 轮廓逐样本重测（BT 逐图独立标定），
    把 BT 功能上线前入库的 px 批次升级成 mm，并按当前规则重判（含 αw>30°）。

    无轮廓/重测失败的样本跳过保持原值。返回摘要字典。
    """
    row = db.get_batch(batch_id)
    if row is None:
        raise HTTPException(404, f'批次 {batch_id} 不存在')
    # 型号有限值文件就用型号的(limits_<型号>.json), 否则回退全局限值;
    # 同时取卡片上的基材厚度作为本批重标定的 BT 锚点
    limits_path = rulecard.limits_file_for(row.get('article') or '') \
        or ai_config.LIMITS_PATH
    limits = metrics.load_limits(limits_path)
    base_mm = (limits or {}).get('base_thickness_mm')
    redone = []       # [(sample_id, 统一指标格式 sample)]
    skipped = []
    for s in db.list_samples(batch_id):
        outer, inner = s.get('outer'), s.get('inner')
        if not outer:
            skipped.append({'sample': s['name'], 'reason': 'no_contours'})
            continue
        try:
            outer_poly = np.asarray(outer, dtype=float)
            inner_poly = np.asarray(inner, dtype=float) if inner else None
            if inner_poly is not None:
                kw = {} if base_mm is None else {'base_thickness_mm': base_mm}
                measures = engine.measure_all(outer_poly, inner_poly, **kw)
            else:
                measures = engine._measures_without_inner(outer_poly)
        except Exception as exc:
            log.exception('重标定失败 batch=%s sample=%s', batch_id, s['name'])
            skipped.append({'sample': s['name'],
                            'reason': '%s: %s' % (type(exc).__name__, exc)})
            continue
        redone.append((s['id'],
                       metrics.from_measures(measures, s['name'],
                                             status=s['status'])))
    if not redone:
        return {'batch_id': batch_id, 'unit': row['unit'], 'recalibrated': 0,
                'skipped': skipped}

    samples = [sample for _, sample in redone]
    unit = metrics.unit_of(samples)
    metrics.apply_limits(samples, limits, unit)   # 限值 + αw>30° 硬规则
    for sample_id, sample in redone:
        db.replace_metrics(sample_id, sample['metrics'])
    if unit != row['unit']:
        db.update_batch_unit(batch_id, unit)
    log.info('批次 %s 重标定: %d 样本 → %s, 跳过 %d',
             batch_id, len(redone), unit, len(skipped))
    return {'batch_id': batch_id, 'unit': unit, 'recalibrated': len(redone),
            'skipped': skipped}


@app.post('/api/batches/{batch_id}/recalibrate')
def recalibrate_batch(batch_id: int):
    """重标定批次为毫米：用库存轮廓重测 + BT 逐图标定 + 重判，写回 db。
    老批次（BT 功能上线前入库的 px 批次）升级用；新批次本来就是 mm。"""
    return _recalibrate_core(_store(), int(batch_id))


@app.post('/api/report')
def generate_report(payload: dict = Body(...)):
    """生成 AI 诊断报告。

    body: {batch_id, use_llm?: true}
    返回 {markdown, artifact, md_path, json_path}。
    """
    batch_id = payload.get('batch_id')
    if batch_id is None:
        raise HTTPException(400, '缺少 batch_id')
    db = _store()
    row = db.get_batch(int(batch_id))
    if row is None:
        raise HTTPException(404, f'批次 {batch_id} 不存在')
    use_llm = bool(payload.get('use_llm', True))
    try:
        from workbench.backend.agent import tools as agent_tools
        book = agent_tools.Ledger()
        res = agent_tools.generate_report(db, batch=int(batch_id),
                                          use_llm=use_llm, book=book)
        # 工具结果里的数值是占位符 [[#N]]，还原成真值再返回
        data = agent_tools.resolve(res['data'], book)
        # 报告入库后从 DB 取最新报告 id 与正文
        report = db.latest_report(int(batch_id))
        return {'batch_id': int(batch_id),
                'report_id': report['id'] if report else None,
                'llm_used': data.get('用了模型') == '是',
                'guard_ok': data.get('数字校验') == '通过',
                'markdown': report['markdown'] if report else ''}
    except Exception:
        log.exception('生成报告失败')
        raise HTTPException(500, '生成报告失败, 请查看后端窗口日志')


@app.get('/api/report/{batch_id}')
def get_report(batch_id: int):
    """获取某批最近一份诊断报告的 markdown 正文。"""
    db = _store()
    report = db.latest_report(batch_id)
    if report is None:
        raise HTTPException(404, '该批次还没有诊断报告')
    return {'batch_id': batch_id, 'report_id': report['id'],
            'markdown': report['markdown'],
            'created_at': report['created_at'],
            'llm_used': report['llm_used'], 'llm_model': report['llm_model'],
            'guard_ok': report['guard_ok']}


@app.post('/api/chat')
def chat(payload: dict = Body(...)):
    """AI 问答。

    body: {question, batch_id?, history?: [{role, content}], use_llm?: true}
    返回 assistant.run 的结果字典（含 answer / tool_calls / ledger 等）。
    """
    question = str(payload.get('question', '')).strip()
    if not question:
        raise HTTPException(400, '问题不能为空')
    batch_id = payload.get('batch_id')
    history = payload.get('history') or []
    use_llm = bool(payload.get('use_llm', True))
    db = _store()
    try:
        result = assistant.run(db, question, batch=batch_id, history=history,
                               use_llm=use_llm)
        # 去掉体积大的 ledger 明细（前端不需要真值对照），只留回答与工具调用
        slim = {k: v for k, v in result.items() if k != 'ledger'}
        return slim
    except Exception:
        log.exception('问答失败')
        raise HTTPException(500, '问答失败, 请查看后端窗口日志')


@app.get('/api/ai/config')
def ai_config_info():
    """AI 配置状态（不返回密钥，只告诉前端有没有配、用什么模型）。"""
    return {'has_api_key': bool(ai_config.LLM_API_KEY),
            'model': ai_config.LLM_MODEL,
            'base_url': ai_config.LLM_BASE_URL}


# 前端构建产物托管(开发时用 Vite dev server 不经过这里; 演示时构建一次)
if DIST_DIR.is_dir():
    _dist = StaticFiles(directory=str(DIST_DIR), html=True)

    @app.get('/')
    def _index():
        # index.html 每次都要新拉(带 ?v= 的强刷也是), 否则浏览器缓存旧包
        return FileResponse(DIST_DIR / 'index.html', headers={
            'Cache-Control': 'no-cache'})

    app.mount('/', _dist, name='static')

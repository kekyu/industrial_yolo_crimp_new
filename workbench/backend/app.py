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
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from workbench.backend import engine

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
    yield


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


@app.post('/api/analyze')
def analyze(file: UploadFile = File(...), imgsz: int = Form(640)):
    if getattr(app.state, 'model', None) is None:
        raise HTTPException(503, '模型未就绪: models/best.onnx 不存在或加载失败')
    content = _read_valid_image(file)
    try:
        return engine.analyze_file(app.state.model, content, file.filename, imgsz)
    except Exception:
        log.exception('analyze 未预期异常')
        raise HTTPException(500, '分析失败, 请查看后端窗口日志')


@app.post('/api/remeasure')
def remeasure(file: UploadFile = File(...), outer: str = Form(...), inner: str = Form('')):
    """编辑轮廓后重测: 纯几何+画图, 无推理, 因此无 503 门禁。
    outer/inner 为点列表 JSON 字符串(inner 空串表示无内轮廓)。"""
    content = _read_valid_image(file)
    outer_poly = _parse_poly(outer, '外轮廓')
    if outer_poly is None:
        raise HTTPException(400, '外轮廓至少 3 个点')
    inner_poly = _parse_poly(inner, '内轮廓')
    try:
        return engine.remeasure(outer_poly, inner_poly, content, file.filename)
    except Exception:
        log.exception('remeasure 未预期异常')
        raise HTTPException(500, '重测失败, 请查看后端窗口日志')


# ---- 批量检测: 选文件夹 → 后台线程逐张 analyze → 结果图 + 汇总 CSV 落新文件夹 ----

_BATCHES = {}            # batch_id -> {total, done, finished, current, output_dir, csv_path, ...}
_batch_lock = threading.Lock()
BATCH_CSV_HEADER = ['sample', 'ch_px', 'cw_px', 'aw_deg', 'la_px', 'status']


def _batch_worker(batch_id, files, out_dir, csv_path, model, imgsz):
    """逐张 engine.analyze_file: 结果图(ok/partial 为 PNG, 其余为原图)写入输出文件夹,
    汇总 CSV 一行一图; 单张异常记 status=error 继续, 不中断整批。"""
    rows = []
    for f in files:
        with _batch_lock:
            _BATCHES[batch_id]['current'] = f.name
        try:
            res = engine.analyze_file(model, f.read_bytes(), f.name, imgsz)
            uri = res['image']
            mime = uri.split(';', 1)[0].rsplit('/', 1)[-1]      # png / jpeg
            ext = 'jpg' if mime == 'jpeg' else mime
            (out_dir / f'{f.stem}.{ext}').write_bytes(
                base64.b64decode(uri.split(',', 1)[1]))
            m = {x['name']: x for x in res['measures']}
            val = lambda n: '' if (m.get(n) is None or m[n]['value'] is None) else m[n]['value']
            status = 'ok_no_strands' if res['status'] == 'partial' else res['status']
            rows.append([res['sample'], val('Ch'), val('Cw'), val('αw'), val('La'), status])
        except Exception:
            log.exception('batch 单图失败: %s', f.name)
            rows.append([f.stem, '', '', '', '', 'error'])
        with _batch_lock:
            _BATCHES[batch_id]['done'] += 1
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as fh:
        fh.write(','.join(BATCH_CSV_HEADER) + '\r\n')
        fh.write('\r\n'.join(','.join(str(c) for c in r) for r in rows))
    with _batch_lock:
        _BATCHES[batch_id]['finished'] = True
        _BATCHES[batch_id]['current'] = ''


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
    with _batch_lock:
        _BATCHES[batch_id] = {
            'batch_id': batch_id, 'folder': str(folder), 'output_dir': str(out_dir),
            'csv_path': str(csv_path), 'total': len(files), 'done': 0,
            'finished': False, 'current': '',
        }
    threading.Thread(target=_batch_worker, daemon=True,
                     args=(batch_id, files, out_dir, csv_path, app.state.model, imgsz)).start()
    log.info('batch %s 开始: %s 共 %d 张 → %s', batch_id, folder, len(files), out_dir)
    return {'batch_id': batch_id, 'total': len(files), 'output_dir': str(out_dir)}


@app.get('/api/batch/{batch_id}')
def batch_status(batch_id: str):
    with _batch_lock:
        b = _BATCHES.get(batch_id)
        if b is None:
            raise HTTPException(404, '批量任务不存在(服务重启后任务状态会清空)')
        return dict(b)


# 前端构建产物托管(开发时用 Vite dev server 不经过这里; 演示时构建一次)
if DIST_DIR.is_dir():
    app.mount('/', StaticFiles(directory=str(DIST_DIR), html=True), name='static')

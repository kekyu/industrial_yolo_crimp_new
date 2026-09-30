# -*- coding: utf-8 -*-
# 偏差说明(相对计划原文): `import app` 拿到的是 app.py 这个 *模块*, 不是 FastAPI 实例。
# 因此原文的 `TestClient(app)` 会 TypeError('module' object is not callable),
# `app.state` 会 AttributeError。最小修正: 模块名 `app` 保留不变
# (test_analyze_413_oversize 的 monkeypatch.setattr(app, 'MAX_UPLOAD_MB', ...) 必须打模块全局),
# ASGI 实例统一走模块属性 `app.app`。用例名与断言与计划完全一致。
import pytest
from fastapi.testclient import TestClient

import app
from fakes import FakeModel, FakeResult


@pytest.fixture(autouse=True)
def _reset_model():
    """每个用例结束后清掉 app.state.model, 避免用例间状态污染。"""
    yield
    if hasattr(app.app.state, 'model'):
        delattr(app.app.state, 'model')


client = TestClient(app.app)   # 不用 with, 不触发 lifespan → 模型不加载


def _jpg(size=(200, 120)):
    from io import BytesIO
    from PIL import Image
    buf = BytesIO()
    Image.new('RGB', size, (40, 40, 40)).save(buf, format='JPEG')
    return buf.getvalue()


OUTER_RECT = '[[10,10],[110,10],[110,50],[10,50]]'
INNER_RECT = '[[35,20],[85,20],[85,40],[35,40]]'


def test_health_503_when_model_not_ready():
    r = client.get('/api/health')
    assert r.status_code == 503
    assert r.json()['status'] == 'model_not_ready'


def test_analyze_503_when_model_not_ready():
    r = client.post('/api/analyze', files={'file': ('x.jpg', b'xx', 'image/jpeg')})
    assert r.status_code == 503


def test_analyze_400_non_image_ext():
    app.app.state.model = FakeModel()
    r = client.post('/api/analyze', files={'file': ('x.txt', b'xx', 'text/plain')})
    assert r.status_code == 400
    assert '不支持' in r.json()['detail']


def test_analyze_400_fake_jpg_content():
    """验收项: .txt 改名成 .jpg 上传 → 400, 提示文案含「请上传 jpg/png/bmp 图片」。"""
    app.app.state.model = FakeModel()
    r = client.post('/api/analyze', files={'file': ('x.jpg', b'this is not an image', 'image/jpeg')})
    assert r.status_code == 400
    assert '请上传 jpg/png/bmp 图片' in r.json()['detail']


def test_analyze_413_oversize(monkeypatch):
    app.app.state.model = FakeModel()
    monkeypatch.setattr(app, 'MAX_UPLOAD_MB', 0.00001)   # 上限压到 ~10 字节
    r = client.post('/api/analyze', files={'file': ('x.jpg', b'x' * 100, 'image/jpeg')})
    assert r.status_code == 413


def test_analyze_500_internal_error_no_stack_leak(monkeypatch):
    """引擎内部异常 → 500, 文案为后端统一提示, 不泄露堆栈。"""
    from io import BytesIO
    from PIL import Image

    def boom(model, file_bytes, filename, imgsz):
        raise RuntimeError('引擎内部错误')

    app.app.state.model = FakeModel()
    monkeypatch.setattr(app.engine, 'analyze_file', boom)
    buf = BytesIO()
    Image.new('RGB', (16, 16), (40, 40, 40)).save(buf, format='JPEG')
    r = client.post('/api/analyze', data={'imgsz': '640'},
                    files={'file': ('x.jpg', buf.getvalue(), 'image/jpeg')})
    assert r.status_code == 500
    assert set(r.json().keys()) == {'detail'}
    assert r.json()['detail'] == '分析失败, 请查看后端窗口日志'


def test_analyze_ok_with_fake_model():
    import numpy as np

    def rect(w, h, dx=0, dy=0):
        return np.array([[dx, dy], [dx + w, dy], [dx + w, dy + h], [dx, dy + h]], dtype=float)

    app.app.state.model = FakeModel(FakeResult(
        [rect(100, 40, 10, 10), rect(50, 20, 35, 20)], [1, 0], [0.9, 0.8]))
    from io import BytesIO
    from PIL import Image
    buf = BytesIO()
    Image.new('RGB', (200, 120), (40, 40, 40)).save(buf, format='JPEG')
    r = client.post('/api/analyze', data={'imgsz': '640'},
                    files={'file': ('x.jpg', buf.getvalue(), 'image/jpeg')})
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'ok'
    assert [m['name'] for m in body['measures']] == ['Ch', 'Cw', 'αw', 'La', 'Bt']
    assert body['calibration'] == {'bt_px': 10.0, 'mm_per_pixel': 0.02,
                                   'base_mm': 0.2}
    assert body['measures'][0]['unit'] == 'mm'
    assert body['image'].startswith('data:image/png;base64,')


def test_health_ok_when_model_ready():
    app.app.state.model = FakeModel()
    assert client.get('/api/health').json() == {'status': 'ok'}


def _remeasure(outer, inner='', file_bytes=None, filename='x.jpg'):
    data = {'outer': outer, 'inner': inner}
    return client.post('/api/remeasure', data=data,
                       files={'file': (filename, file_bytes or _jpg(), 'image/jpeg')})


def test_remeasure_ok_without_model():
    """remeasure 纯几何, 不依赖模型: 模型未加载时也应 200(区别于 /api/analyze)。"""
    r = _remeasure(OUTER_RECT, INNER_RECT)
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'ok'
    assert [m['name'] for m in body['measures']] == ['Ch', 'Cw', 'αw', 'La', 'Bt']
    assert body['calibration']['mm_per_pixel'] == 0.02
    assert body['image'].startswith('data:image/png;base64,')
    assert body['outer'] == [[10.0, 10.0], [110.0, 10.0], [110.0, 50.0], [10.0, 50.0]]


def test_remeasure_partial_with_empty_inner():
    """inner 空字符串(前端 partial 编辑场景)→ 200 partial, αw 为 None。"""
    r = _remeasure(OUTER_RECT, '')
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'partial'
    assert body['measures'][2]['value'] is None
    assert body['inner'] is None


def test_remeasure_400_bad_json():
    r = _remeasure('not a json')
    assert r.status_code == 400
    assert '轮廓数据无效' in r.json()['detail']


def test_remeasure_400_too_few_points():
    r = _remeasure('[[0,0],[10,10]]')
    assert r.status_code == 400
    assert '至少 3 个点' in r.json()['detail']


def test_remeasure_400_non_numeric_coords():
    r = _remeasure('[[0,0],["a","b"],[2,2]]')
    assert r.status_code == 400
    assert '轮廓数据无效' in r.json()['detail']


def test_remeasure_400_inner_too_few_points():
    r = _remeasure(OUTER_RECT, '[[0,0],[10,10]]')
    assert r.status_code == 400
    assert '内轮廓至少 3 个点' in r.json()['detail']


# ---- 批量检测 /api/batch ----

def test_batch_503_no_model():
    r = client.post('/api/batch', json={'folder': 'C:/any'})
    assert r.status_code == 503


def test_batch_400_folder_not_found():
    app.app.state.model = FakeModel()
    r = client.post('/api/batch', json={'folder': 'C:/definitely/not/exists_xyz'})
    assert r.status_code == 400
    assert '不存在' in r.json()['detail']


def test_batch_404_unknown_id():
    r = client.get('/api/batch/no-such-id')
    assert r.status_code == 404


def test_batch_ok_writes_images_and_csv(tmp_path):
    """两张图跑批: 结果图落输出文件夹, 汇总 CSV 一行一图, 轮询到 finished。"""
    import time
    from io import BytesIO
    from pathlib import Path
    import numpy as np
    from PIL import Image
    from fakes import FakeResult

    def rect(w, h, dx=0, dy=0):
        return np.array([[dx, dy], [dx + w, dy], [dx + w, dy + h], [dx, dy + h]], dtype=float)

    for name in ('a.jpg', 'b.jpg'):
        buf = BytesIO()
        Image.new('RGB', (200, 120), (40, 40, 40)).save(buf, format='JPEG')
        (tmp_path / name).write_bytes(buf.getvalue())

    app.app.state.model = FakeModel(FakeResult(
        [rect(100, 40, 10, 10), rect(50, 20, 35, 20)], [1, 0], [0.9, 0.8]))
    r = client.post('/api/batch', json={'folder': str(tmp_path)})
    assert r.status_code == 200
    body = r.json()
    assert body['total'] == 2 and body['batch_id']
    out = Path(body['output_dir'])

    deadline = time.time() + 10
    while True:
        s = client.get('/api/batch/' + body['batch_id']).json()
        if s['finished']:
            break
        assert time.time() < deadline, 'batch 未在 10s 内完成'
        time.sleep(0.05)
    assert s['done'] == 2 and s['current'] == ''
    assert out.is_dir()
    assert sorted(p.stem for p in out.glob('*.png')) == ['a', 'b']
    csv_path = next(out.glob('*_measure.csv'))
    # 注意 read_text 会做通用换行转换(CRLF→LF), 用 splitlines() 拆行
    lines = csv_path.read_text(encoding='utf-8-sig').strip().splitlines()
    assert lines[0].startswith(
        'sample,ch_mm,cw_mm,aw_deg,la_mm,bt_mm,bt_px,mm_per_pixel,status')
    assert len(lines) == 3 and lines[1].startswith('a,') and lines[2].startswith('b,')
    # 合成夹具: BT=10px→0.02mm/px; Ch=40px→0.8, Cw=100px→2.0, Bt=0.2;
    # 矩形无 V 槽 → αw/La 为空
    assert lines[1] == 'a,0.8,2.0,,,0.2,10.0,0.02,ok'
    assert lines[2] == 'b,0.8,2.0,,,0.2,10.0,0.02,ok'
    # labels: 每张图一份 YOLO seg txt, 落 out/labels/{stem}.txt
    # class 1 = crimp border (外), 0 = copper strands (内); 坐标归一化到 0-1
    labels_dir = out / 'labels'
    assert labels_dir.is_dir()
    assert sorted(p.stem for p in labels_dir.glob('*.txt')) == ['a', 'b']
    a_lines = (labels_dir / 'a.txt').read_text(encoding='utf-8').splitlines()
    assert len(a_lines) == 2                          # outer + inner 各一行
    assert a_lines[0].startswith('1 ')                # outer = class 1
    assert a_lines[1].startswith('0 ')                # inner = class 0
    # 归一化坐标: 0-1 之间, 6 位小数
    first_coord = float(a_lines[0].split()[1])
    assert 0.0 <= first_coord <= 1.0
    # 原图 200x120, outer 第一个点 (10, 10) → 归一化 10/200=0.05, 10/120≈0.083333
    assert abs(first_coord - 0.050000) < 1e-6


# ---- 删除批次 /api/batches/{id} ----

def _seed_store(tmp_path):
    """注入一个 tmp 数据库给 app.state.store, 避免污染真实 crimp.db。
    返回该 Store 实例。"""
    db = app.store.Store(tmp_path / 'test.db')
    app.app.state.store = db
    return db


def _seed_batch_with_samples(db, name='del-test'):
    """建一个批次, 灌 2 个样本 + 4 个指标, 返回 batch_id。"""
    batch_id = db.upsert_batch(name=name, unit='px', note='seed')
    for sname, metrics_rows in [
        ('s1', [{'name': 'CH', 'value': '210.0', 'unit': 'px', 'pass': 'unknown'},
                {'name': 'CWM', 'value': '430.0', 'unit': 'px', 'pass': 'unknown'}]),
        ('s2', [{'name': 'CH', 'value': '215.0', 'unit': 'px', 'pass': 'unknown'}]),
    ]:
        sid = db.upsert_sample(batch_id, name=sname, status='ok')
        db.replace_metrics(sid, metrics_rows)
    return batch_id


def test_delete_batch_cascades(tmp_path):
    """删 batches 一行 → 下属 samples/metrics 自动跟着消失 (schema ON DELETE CASCADE)。"""
    db = _seed_store(tmp_path)
    batch_id = _seed_batch_with_samples(db)

    # 删前: 1 批 + 2 样 + 3 指标
    assert len(db.list_batches()) == 1
    assert len(db.list_samples(batch_id)) == 2
    before_metric_count = db.conn.execute(
        "SELECT COUNT(*) FROM metrics").fetchone()[0]
    assert before_metric_count == 3

    r = client.delete('/api/batches/' + str(batch_id))
    assert r.status_code == 200
    assert r.json() == {'deleted': batch_id, 'rows': 1}

    # 删后: 批次没了, 样本也没了, 指标也没了
    assert db.list_batches() == []
    assert db.list_samples(batch_id) == []
    after_metric_count = db.conn.execute(
        "SELECT COUNT(*) FROM metrics").fetchone()[0]
    assert after_metric_count == 0
    # reports 表虽然没数据, 但表结构应该在, 不影响
    assert db.conn.execute(
        "SELECT COUNT(*) FROM reports WHERE batch_id=?",
        (batch_id,)).fetchone()[0] == 0


def test_delete_batch_404_when_not_exists(tmp_path):
    """删一个不存在的 id → 404, 文案含「不存在」。"""
    _seed_store(tmp_path)
    r = client.delete('/api/batches/99999')
    assert r.status_code == 404
    assert '不存在' in r.json()['detail']


def test_delete_batch_idempotent_second_call_404(tmp_path):
    """删一次后, 同 id 再删 → 404 (没有残留)。"""
    db = _seed_store(tmp_path)
    batch_id = _seed_batch_with_samples(db)

    first = client.delete('/api/batches/' + str(batch_id))
    second = client.delete('/api/batches/' + str(batch_id))
    assert first.status_code == 200
    assert second.status_code == 404


def test_delete_batch_does_not_touch_other_batches(tmp_path):
    """删一批不影响另一批的样本/指标。"""
    db = _seed_store(tmp_path)
    keep_id = _seed_batch_with_samples(db, name='keep')
    del_id = _seed_batch_with_samples(db, name='del')

    r = client.delete('/api/batches/' + str(del_id))
    assert r.status_code == 200

    assert len(db.list_batches()) == 1
    assert db.list_batches()[0]['id'] == keep_id
    # 留下的批次样本数不变
    assert len(db.list_samples(keep_id)) == 2
    # 删掉的批次样本没了
    assert db.list_samples(del_id) == []


# ---- 持久态复核: outer/inner 存 db, 后端重启后还能捞出来 ----

def test_schema_migrates_old_db_adds_outer_inner_columns(tmp_path):
    """旧库(没 outer_json/inner_json 列) → Store() 启动时 ALTER 补上, 不丢数据。"""
    import sqlite3
    db_path = tmp_path / 'old.db'
    # 手动造一个旧 schema 的库(模拟升级前), 不含 outer_json/inner_json
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE batches (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE,
                             created_at TEXT, source_csv TEXT DEFAULT '', unit TEXT DEFAULT 'px',
                             note TEXT DEFAULT '');
        CREATE TABLE samples (id INTEGER PRIMARY KEY AUTOINCREMENT,
                              batch_id INTEGER, no TEXT DEFAULT '', name TEXT,
                              status TEXT DEFAULT '', overlay_path TEXT DEFAULT '',
                              image_path TEXT DEFAULT '');
        CREATE TABLE metrics (id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id INTEGER,
                              seq INTEGER DEFAULT 0, name TEXT, value TEXT,
                              unit TEXT DEFAULT '', pass TEXT DEFAULT 'unknown');
    """)
    conn.execute("INSERT INTO batches (name, created_at) VALUES ('old', '2026-01-01')")
    conn.execute("INSERT INTO samples (batch_id, no, name, status) VALUES (1, '01', 's1', 'ok')")
    conn.commit()
    conn.close()

    # 现在用 Store 打开: 应自动 ALTER 加两列, 旧行还在
    db = app.store.Store(db_path)
    cols = {row[1] for row in db.conn.execute("PRAGMA table_info(samples)")}
    assert 'outer_json' in cols and 'inner_json' in cols
    samples = db.list_samples(1)
    assert len(samples) == 1
    assert samples[0]['name'] == 's1'          # 旧行没丢
    assert samples[0]['outer'] is None         # 旧列没有点集 → None


def test_upsert_sample_persists_outer_inner_and_restores(tmp_path):
    """upsert_sample 带 outer_json/inner_json → find_sample 还原成 outer/inner 列表。"""
    db = _seed_store(tmp_path)
    batch_id = db.upsert_batch(name='persist-test')
    import json
    outer = [[10, 10], [110, 10], [110, 50], [10, 50]]
    inner = [[35, 20], [85, 20], [85, 40], [35, 40]]
    db.upsert_sample(batch_id, name='s1', status='ok',
                     outer_json=json.dumps(outer), inner_json=json.dumps(inner))

    got = db.find_sample(batch_id, 's1')
    assert got['outer'] == outer
    assert got['inner'] == inner
    # list_samples 也要还原
    for s in db.list_samples(batch_id):
        if s['name'] == 's1':
            assert s['outer'] == outer and s['inner'] == inner


def test_db_review_endpoints_load_persisted_contours(tmp_path):
    """/api/ingest 带 outer/inner 存库 → GET /api/batches/{id}/samples 列出,
    GET /api/batches/{id}/sample/{name} 回原图 data URI + outer/inner + measures。
    模拟"后端重启"靠的是 db, 不靠内存 _BATCHES, 所以这条链路是永久可复核的入口。
    """
    db = _seed_store(tmp_path)
    # 写一张真实图到磁盘, ingest 时 file_path 指向它, detail 接口要能读出来
    img_path = tmp_path / 's1.png'
    img_path.write_bytes(b'\x89PNG\r\n\x1a\n')   # PNG 魔数即可过 isfile 检查

    outer = [[10, 10], [110, 10], [110, 50], [10, 50]]
    r = client.post('/api/ingest', json={
        'sample': 's1',
        'measures': [{'name': 'Ch', 'value': '210.0', 'unit': 'px', 'pass': 'unknown'}],
        'status': 'ok',
        'batch_name': 'review-test',
        'outer': outer,
        'inner': None,
        'file_path': str(img_path),
    })
    assert r.status_code == 200, r.text
    batch_id = r.json()['batch_id']

    # 列样本: outer 字段非空(列表)表示有轮廓可改
    r = client.get('/api/batches/' + str(batch_id) + '/samples')
    assert r.status_code == 200
    rows = r.json()['samples']
    assert len(rows) == 1 and rows[0]['sample'] == 's1'
    assert rows[0]['outer'] == outer

    # 单张详情: 回原图 data URI + outer/inner + measures(名字反查回 Ch)
    r = client.get('/api/batches/' + str(batch_id) + '/sample/s1')
    assert r.status_code == 200, r.text
    data = r.json()
    assert data['sample'] == 's1'
    assert data['image'].startswith('data:image/png;base64,')
    assert data['outer'] == outer and data['inner'] is None
    assert any(m['name'] == 'Ch' for m in data['measures'])   # CH 反查回 Ch
    assert data['file_path'].endswith('s1.png')


def test_ingest_syncs_png_and_labels_when_batch_has_results_dir(tmp_path):
    """复核改轮廓保存时, batch 有 results_dir → 重画 PNG + 重写 labels .txt。

    场景: 批量跑完写了一张 PNG + labels, 用户改了 outer 后保存, /api/ingest
    要把 results_dir 里那张 PNG 和 labels 都覆盖更新。
    """
    from pathlib import Path
    from PIL import Image
    from io import BytesIO

    db = _seed_store(tmp_path)
    # 模拟批量跑完: 建一个 results_dir, 里面放"旧"的 PNG + labels + 原图
    results_dir = tmp_path / 'fake_result'
    results_dir.mkdir()
    (results_dir / 'labels').mkdir()
    # 原图(用 PIL 生成一张真实的 jpg, 让 remeasure 能读能画)
    img_path = tmp_path / 's1.jpg'
    Image.new('RGB', (200, 120), (40, 40, 40)).save(img_path, format='JPEG')
    # "旧" PNG 和 labels(占位, 稍后应该被覆盖)
    old_png = results_dir / 's1.png'
    old_png.write_bytes(b'OLD-PNG-BYTES')
    old_labels = results_dir / 'labels' / 's1.txt'
    old_labels.write_text('1 0.000000 0.000000\n', encoding='utf-8')

    # 建一个 batch, results_dir 写进 db(模拟 _batch_worker 入库)
    batch_id = db.upsert_batch(name='sync-test', results_dir=str(results_dir))

    # 调 /api/ingest: 带 batch_id + outer + file_path → 触发磁盘同步
    outer = [[10, 10], [110, 10], [110, 50], [10, 50]]
    inner = [[35, 20], [85, 20], [85, 40], [35, 40]]
    r = client.post('/api/ingest', json={
        'sample': 's1',
        'measures': [{'name': 'Ch', 'value': '210.0', 'unit': 'px', 'pass': 'unknown'}],
        'status': 'ok',
        'batch_id': batch_id,
        'outer': outer,
        'inner': inner,
        'file_path': str(img_path),
    })
    assert r.status_code == 200, r.text
    body = r.json()
    # 同步成功: 返回了 PNG 和 labels 的路径
    assert body['synced_png'].endswith('s1.png')
    assert body['synced_labels'].endswith('s1.txt')

    # PNG 被覆盖成真 PNG 字节(以 \x89PNG 开头), 不再是 OLD-PNG-BYTES
    new_png_bytes = Path(body['synced_png']).read_bytes()
    assert new_png_bytes[:8] == b'\x89PNG\r\n\x1a\n'
    assert new_png_bytes != b'OLD-PNG-BYTES'

    # labels 被重写: outer=class 1, inner=class 0, 坐标归一化
    new_labels = Path(body['synced_labels']).read_text(encoding='utf-8').splitlines()
    assert len(new_labels) == 2
    assert new_labels[0].startswith('1 ') and new_labels[1].startswith('0 ')
    # 第一个点 (10, 10) / 原图 200x120 → 0.050000, 0.083333
    assert abs(float(new_labels[0].split()[1]) - 0.050000) < 1e-6
    assert abs(float(new_labels[0].split()[2]) - (10/120)) < 1e-6

    # db 里的 outer/inner 也被更新(同步失败不阻塞入库, 入库正常)
    got = db.find_sample(batch_id, 's1')
    assert got['outer'] == outer and got['inner'] == inner


def test_ingest_skips_disk_sync_when_batch_has_no_results_dir(tmp_path):
    """batch 没 results_dir(单图入库 / 老批次) → 不触发磁盘同步, 正常入库。"""
    from pathlib import Path
    from PIL import Image

    db = _seed_store(tmp_path)
    img_path = tmp_path / 's2.jpg'
    Image.new('RGB', (200, 120), (40, 40, 40)).save(img_path, format='JPEG')
    # batch 不带 results_dir(默认空串, 模拟单图入库流程)
    batch_id = db.upsert_batch(name='no-sync-test')

    r = client.post('/api/ingest', json={
        'sample': 's2',
        'measures': [{'name': 'Ch', 'value': '210.0', 'unit': 'px', 'pass': 'unknown'}],
        'status': 'ok',
        'batch_id': batch_id,
        'outer': [[10, 10], [110, 10], [110, 50], [10, 50]],
        'inner': None,
        'file_path': str(img_path),
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['synced_png'] == '' and body['synced_labels'] == ''
    # 入库正常
    assert body['sample_count'] == 1


def test_schema_migrates_old_db_adds_batches_results_dir_column(tmp_path):
    """旧库(没 batches.results_dir 列) → Store() 启动时 ALTER 补上, 不丢数据。"""
    import sqlite3
    db_path = tmp_path / 'old_no_results_dir.db'
    # 手动造一个旧 schema(没 results_dir 列)
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE batches (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE,
                             created_at TEXT, source_csv TEXT DEFAULT '',
                             unit TEXT DEFAULT 'px', note TEXT DEFAULT '');
        CREATE TABLE samples (id INTEGER PRIMARY KEY AUTOINCREMENT,
                              batch_id INTEGER, no TEXT DEFAULT '', name TEXT,
                              status TEXT DEFAULT '');
    """)
    conn.execute("INSERT INTO batches (name, created_at) VALUES ('old', '2026-01-01')")
    conn.commit()
    conn.close()

    # 打开: 应自动 ALTER 加 results_dir
    db = app.store.Store(db_path)
    cols = {row[1] for row in db.conn.execute("PRAGMA table_info(batches)")}
    assert 'results_dir' in cols
    # 旧行还在, results_dir 默认空串
    row = db.get_batch(1)
    assert row['name'] == 'old'
    assert row['results_dir'] == ''


# ---- 重标定: px 老批次 → mm ----

def test_recalibrate_404_when_batch_not_exists(tmp_path):
    _seed_store(tmp_path)
    r = client.post('/api/batches/99999/recalibrate')
    assert r.status_code == 404


def test_recalibrate_px_batch_to_mm(tmp_path):
    """px 老批次(带 outer/inner) → 重测 + BT 逐图标定 → 指标与批次单位变 mm。"""
    import json
    db = _seed_store(tmp_path)
    # 合成矩形夹具: 外 100x40@(10,10), 内 50x20@(35,20) → BT=10px → 0.02mm/px
    outer = [[10, 10], [110, 10], [110, 50], [10, 50]]
    inner = [[35, 20], [85, 20], [85, 40], [35, 40]]
    batch_id = db.upsert_batch(name='old-px', unit='px')
    sid = db.upsert_sample(batch_id, name='s1', status='ok',
                           outer_json=json.dumps(outer),
                           inner_json=json.dumps(inner))
    db.replace_metrics(sid, [
        {'name': 'CH', 'value': '40.0', 'unit': 'px', 'pass': 'unknown'},
        {'name': 'CWM', 'value': '100.0', 'unit': 'px', 'pass': 'unknown'}])

    r = client.post('/api/batches/%d/recalibrate' % batch_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['unit'] == 'mm' and body['recalibrated'] == 1
    assert body['skipped'] == []
    assert db.get_batch(batch_id)['unit'] == 'mm'
    got = {m['name']: m for m in db.find_sample(batch_id, 's1')['metrics']}
    assert got['CH']['value'] == '0.8' and got['CH']['unit'] == 'mm'
    assert got['CWM']['value'] == '2.0' and got['CWM']['unit'] == 'mm'
    assert got['BT']['value'] == '0.2' and got['BT']['unit'] == 'mm'


def test_recalibrate_skips_samples_without_contours(tmp_path):
    """样本没存轮廓 → 跳过保持原值; 整批都无轮廓时 unit 不变。"""
    db = _seed_store(tmp_path)
    batch_id = _seed_batch_with_samples(db)      # 无轮廓的 px 批次
    r = client.post('/api/batches/%d/recalibrate' % batch_id)
    assert r.status_code == 200
    body = r.json()
    assert body['recalibrated'] == 0 and body['unit'] == 'px'
    assert len(body['skipped']) == 2
    assert db.get_batch(batch_id)['unit'] == 'px'


# ---- 支撑角硬规则: αw > 30° 判不合格(与限值文件无关, 始终生效) ----

def _aw_samples(deg):
    return [{'sample': 's1', 'status': 'ok', 'metrics': [
        {'name': 'AW', 'value': str(deg), 'unit': 'deg', 'pass': 'unknown'},
        {'name': 'CH', 'value': '0.8', 'unit': 'mm', 'pass': 'unknown'}]}]


def test_aw_rule_fails_above_30_even_on_unit_mismatch():
    """限值 px vs 批次 mm 单位错配 → 长度项不判, 但 αw>30° 仍判 Fail。"""
    from workbench.backend.ai import metrics as ai_metrics
    samples = _aw_samples(35.5)
    limits = ai_metrics.load_limits(app.ai_config.LIMITS_PATH)   # px 示例限值
    info = ai_metrics.apply_limits(samples, limits, 'mm')
    assert info['applied'] is False and info['reason'] == 'unit_mismatch'
    aw = samples[0]['metrics'][0]
    assert aw['pass'] == 'fail' and aw['rule'] == 'aw_gt_30'
    assert aw['limit'] == 30.0 and aw['kind'] == 'upper' and aw['dev'] == 5.5
    assert samples[0]['metrics'][1]['pass'] == 'unknown'         # 长度项不判
    assert info['aw_rule'] == {'threshold': 30.0, 'failed': 1}


def test_aw_rule_passes_at_or_below_30():
    """边界值 30° 算合格; 合格项也带上限值 30° 供展示。"""
    from workbench.backend.ai import metrics as ai_metrics
    samples = _aw_samples(30.0)
    info = ai_metrics.apply_limits(samples, None, 'mm')
    aw = samples[0]['metrics'][0]
    assert aw['pass'] == 'pass' and aw['limit'] == 30.0
    assert info['aw_rule']['failed'] == 0


def test_report_lists_aw_rule_failure_on_mm_batch(tmp_path):
    """mm 批次(限值单位错配)的 AI 报告: αw>30° 进超标项, 长度项显示未判定。"""
    from workbench.backend.ai import ai_report
    samples = [{'sample': 's1', 'status': 'ok', 'metrics': [
        {'name': 'CH', 'value': '0.839', 'unit': 'mm', 'pass': 'unknown'},
        {'name': 'AW', 'value': '35.5', 'unit': 'deg', 'pass': 'unknown'}]}]
    res = ai_report.run_from_samples(samples, out_dir=str(tmp_path),
                                     use_llm=False, source='t')
    md = res['artifact']['markdown']
    assert '判定单位：mm' in md
    assert '支撑角' in md                       # 结论里的规则说明行
    assert '上限 30.00 deg' in md               # 超标项的限值回显
    assert '| AW | 35.5 | deg | Fail |' in md   # 表格判定列
    assert '| CH | 0.839 | mm | 未判定 |' in md

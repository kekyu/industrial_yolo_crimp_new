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
    assert [m['name'] for m in body['measures']] == ['Ch', 'Cw', 'αw', 'La']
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
    assert [m['name'] for m in body['measures']] == ['Ch', 'Cw', 'αw', 'La']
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
    assert lines[0].startswith('sample,ch_px,cw_px,aw_deg,la_px,status')
    assert len(lines) == 3 and lines[1].startswith('a,') and lines[2].startswith('b,')

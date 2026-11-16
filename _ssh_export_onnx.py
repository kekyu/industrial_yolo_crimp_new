# -*- coding: utf-8 -*-
"""临时: 把远程 best.pt 导出成 ONNX 并下载回本地(用完即删)

用法(本地 Python 直接 Run, 和 _ssh_predict.py 同理):
  1. 确认 AutoDL 实例已开机(连接信息变了就更新下面 HOST/PORT/PWD)
  2. Run 本文件 -> C:\\IndustrialYOLO\\models\\best.onnx
"""
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')   # 远程输出含 emoji, GBK 会崩

# noinspection PyUnresolvedReferences
import paramiko

# 连接信息从环境变量读取, 不要写进仓库
HOST = os.environ.get('AUTODL_HOST', '')
PORT = int(os.environ.get('AUTODL_PORT', '0') or 0)
USER = os.environ.get('AUTODL_USER', 'root')
PWD = os.environ.get('AUTODL_PWD', '')
PY = '/root/miniconda3/envs/industrialyolo/bin/python'
WEIGHTS = '/root/autodl-tmp/crimp/yolo_dataset/runs/crimp_seg_v1/weights/best.pt'
REMOTE_SCRIPT = '/root/autodl-tmp/crimp/scripts/export_onnx.py'
LOCAL_OUT = r'C:\IndustrialYOLO\models\best.onnx'

EXPORT_SCRIPT = '''# -*- coding: utf-8 -*-
"""远程导出 best.pt -> best.onnx(由 _ssh_export_onnx.py 上传)"""
from ultralytics import YOLO

m = YOLO(%r)
p = m.export(format='onnx', imgsz=1024, dynamic=False, opset=12)
print('EXPORTED:', p)

import onnx
model = onnx.load(p)
print('inputs :', [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input])
print('outputs:', [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output])
''' % WEIGHTS


def main():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, PORT, USER, PWD, timeout=15)
    sftp = c.open_sftp()

    # 1) 远程装 onnx(导出必需, 8.3.0 环境里没有)
    print('[1/4] 安装 onnx 到远程环境(已装则秒过)...')
    _, o, e = c.exec_command(f'{PY} -m pip install onnx -q', timeout=300)
    o.read(); e.read()   # 依赖冲突警告(numpy)不是失败, 忽略
    print('     onnx 就绪')

    # 2) 上传导出脚本
    os.makedirs(os.path.dirname(REMOTE_SCRIPT), exist_ok=True)
    with open('_export_onnx_tmp.py', 'w', encoding='utf-8') as f:
        f.write(EXPORT_SCRIPT)
    sftp.put('_export_onnx_tmp.py', REMOTE_SCRIPT)
    os.remove('_export_onnx_tmp.py')
    print(f'[2/4] 已上传导出脚本 -> {REMOTE_SCRIPT}')

    # 3) 远程导出
    print('[3/4] 远程导出 best.pt -> best.onnx(约 1~2 分钟)...')
    _, o, e = c.exec_command(f'{PY} {REMOTE_SCRIPT}', timeout=600)
    out = o.read().decode('utf-8', 'replace')
    print('     ' + out.replace('\n', '\n     '))
    err_tail = e.read().decode('utf-8', 'replace')[-500:]
    if 'EXPORTED:' not in out:
        raise SystemExit('!! 导出失败:\n' + err_tail)

    # 4) 下载
    os.makedirs(os.path.dirname(LOCAL_OUT), exist_ok=True)
    sftp.get(WEIGHTS.replace('.pt', '.onnx'), LOCAL_OUT)
    print(f'[4/4] 已下载 -> {LOCAL_OUT} ({os.path.getsize(LOCAL_OUT)/1e6:.1f} MB)')
    c.close()


if __name__ == '__main__':
    main()

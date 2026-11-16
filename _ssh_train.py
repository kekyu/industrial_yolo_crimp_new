# -*- coding: utf-8 -*-
"""临时: 传 predict 新版 + 后台启动完整训练 + 轮询进度(用完即删)"""
import os
import time

import paramiko

# 连接信息从环境变量读取, 不要写进仓库
HOST = os.environ.get('AUTODL_HOST', '')
PORT = int(os.environ.get('AUTODL_PORT', '0') or 0)
USER = os.environ.get('AUTODL_USER', 'root')
PWD = os.environ.get('AUTODL_PWD', '')
PROJ = '/tmp/pycharm_project_0cd857b5'
RUNS = '/root/autodl-tmp/crimp/yolo_dataset/runs/crimp_seg_v1'
CSV = RUNS + '/results.csv'
LOG = '/root/autodl-tmp/crimp/train_log.txt'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, PORT, USER, PWD, timeout=15)

# 1) 传新版 predict(默认 CONF=0.5)
sftp = c.open_sftp()
sftp.put(r'C:\IndustrialYOLO\predict_yolo11_seg.py', f'{PROJ}/predict_yolo11_seg.py')
sftp.close()
print('[已上传 predict_yolo11_seg.py(CONF=0.5)]')

# 2) 旧训练结果归档, 后台启动新训练
launch = (
    f"mkdir -p {PROJ} && cd {PROJ} && "
    f"mv {RUNS} {RUNS}_old32 2>/dev/null; "
    f"nohup /root/miniconda3/envs/industrialyolo/bin/python train_yolo11_seg.py "
    f"> {LOG} 2>&1 & echo $!"
)
_, out, _ = c.exec_command(launch, timeout=30)
pid = out.read().decode().strip()
print(f'[训练已启动] PID={pid}, 日志: {LOG}')

# 3) 轮询: 每 30 秒看一次进度, 进程结束或超 9 分钟就停
for i in range(18):
    time.sleep(30)
    _, o1, _ = c.exec_command(f"ps -p {pid} >/dev/null 2>&1 && echo RUN || echo DONE", timeout=30)
    st = o1.read().decode().strip()
    _, o2, _ = c.exec_command(f"tail -2 {CSV} 2>/dev/null | cut -d, -f1,10,13,14", timeout=30)
    prog = o2.read().decode('utf-8', 'replace').strip()
    print(f'[+{30*(i+1)}s {st}] {prog}')
    if st == 'DONE':
        break

# 4) 收尾: 日志尾部 + 最终指标
_, o3, _ = c.exec_command(
    f"echo '=== 训练日志尾部 ==='; tail -8 {LOG}; "
    f"echo '=== 最终指标(最后一轮) ==='; tail -1 {CSV} | cut -d, -f1,10,13,14; "
    f"echo '=== 权重 ==='; ls -l {RUNS}/weights/ 2>/dev/null", timeout=30)
print(o3.read().decode('utf-8', 'replace'))

# 5) 验证集结果(val_batch 预测图 + 指标 + 权重)下载回本地 IndustrialYOLO
LOCAL_RUN = r'C:\IndustrialYOLO\train_download\crimp_seg_v1'
os.makedirs(LOCAL_RUN, exist_ok=True)
sftp = c.open_sftp()
n = 0
for fn in sftp.listdir(RUNS):
    if fn.startswith('val_batch') or fn in ('results.csv', 'results.png', 'confusion_matrix.png'):
        sftp.get(f'{RUNS}/{fn}', os.path.join(LOCAL_RUN, fn))
        n += 1
for fn in ('best.pt', 'last.pt'):
    try:
        sftp.get(f'{RUNS}/weights/{fn}', os.path.join(LOCAL_RUN, fn))
        n += 1
    except IOError:
        pass
sftp.close()
print(f'[验证集结果 {n} 个文件已下载到 {LOCAL_RUN}]')
c.close()

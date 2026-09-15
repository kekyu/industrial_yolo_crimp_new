# -*- coding: utf-8 -*-
"""临时: 把 A/B 定位实验(debug_ab_crop_mask.py)传到 AutoDL 跑,
dump 的 mask PNG + 坐标日志自动下载回本地。

用法(本地 PyCharm 直接 Run 本文件, 用本地 Python):
  1. 确认 AutoDL 实例已开机(关机时连不上)
  2. Run 本文件, 结果出现在:
     C:\\IndustrialYOLO\\pred_download\\ab_crop\\
       *_i0_RAW_BEFORE_CROP.png  crop_mask() 之前的原始 mask(letterbox 尺寸黑白图)
       *_i0_RAW_AFTER_CROP.png   crop_mask() 之后的原始 mask
       ab_log.txt                每张图每个检出的 bbox xyxy(原图 + letterbox 坐标)
  3. 控制台会打印远程输出(每个检出的 xyxy 表)

对照: 与 pred_download\\val\\mask_dump\\ 里旧的 _p1_* 图(process_mask 之后的 dump)
     并排比较; RAW_AFTER_CROP 与它应该是同一时点的同一像素(sanity check)。

注意: 本脚本必须在【本地 Python】下运行(它是从本机连 AutoDL 的桥),
     别用 PyCharm 的 AutoDL 远程解释器跑。
"""
import os

# noinspection PyUnresolvedReferences
import paramiko

HOST, PORT, USER, PWD = 'connect.westc.seetacloud.com', 54372, 'root', 'FUK5ffk80ft2'
# AutoDL 控制台"实例开机"后如果 ssh 命令变了, 就把上面一行换成控制台最新的

PY = '/root/miniconda3/envs/industrialyolo/bin/python'   # 远程装了 ultralytics 的环境
REMOTE_SCRIPT = '/root/autodl-tmp/crimp/scripts/debug_ab_crop_mask.py'
LOCAL_SCRIPT = r'C:\IndustrialYOLO\debug_ab_crop_mask.py'
REMOTE_IN = '/root/autodl-tmp/crimp/yolo_dataset/images/val'   # 与上次 DUMP_MASKS 相同的图
REMOTE_OUT = '/root/autodl-tmp/crimp/ab_crop_dump'
LOCAL_OUT = rf'C:\IndustrialYOLO\pred_download\ab_crop'
CONF = 0.5
LIMIT = 'all'    # 先看前几张改成 3


def main():
    if not os.path.isfile(LOCAL_SCRIPT):
        raise SystemExit('!! 本脚本要在本地 Windows 上跑(它是从本机连 AutoDL 的桥)。\n'
                         '   PyCharm: Run -> Edit Configurations, 把解释器换成本地 Python 再 Run。')
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, PORT, USER, PWD, timeout=15)
    sftp = c.open_sftp()

    # 1) 上传 A/B 实验脚本
    _, o, _ = c.exec_command(f'mkdir -p {os.path.dirname(REMOTE_SCRIPT)}', timeout=15)
    o.read()
    sftp.put(LOCAL_SCRIPT, REMOTE_SCRIPT)
    print(f'[1/3] 已上传 debug_ab_crop_mask.py -> {REMOTE_SCRIPT}')

    # 2) 远程运行(输入目录/输出目录/置信度/张数作为参数传入)
    cmd = f'rm -rf {REMOTE_OUT} && {PY} {REMOTE_SCRIPT} {REMOTE_IN} {REMOTE_OUT} {CONF} {LIMIT}'
    _, out, err = c.exec_command(cmd, timeout=600)
    print(f'[2/3] 远程 A/B 实验输出:\n{out.read().decode("utf-8", "replace").strip()}')
    err_tail = err.read().decode('utf-8', 'replace')
    if err_tail.strip():
        print(f'[!] stderr 尾部: {err_tail.strip()[-800:]}')

    # 3) dump 下载回本地
    os.makedirs(LOCAL_OUT, exist_ok=True)
    n = 0
    for fn in sorted(sftp.listdir(REMOTE_OUT)):
        if fn.endswith('.png') or fn == 'ab_log.txt':
            sftp.get(f'{REMOTE_OUT}/{fn}', os.path.join(LOCAL_OUT, fn))
            n += 1
    print(f'[3/3] dump {n} 个文件已下载到 {LOCAL_OUT}')
    print('完成! 打开上面本地文件夹, 成对比较 *_RAW_BEFORE_CROP.png / *_RAW_AFTER_CROP.png。')

    sftp.close()
    c.close()


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""临时: 把 predict 传到 AutoDL 跑一遍, 产出的图片/标注自动下载回本地 IndustrialYOLO(用完即删)

用法(本地 PyCharm 直接 Run 本文件):
  1. 确认 AutoDL 实例已开机(关机时连不上; 开机后端口/密码变了就更新下面的连接信息)
  2. 改 MODE: 'val' = 验证集(训练时没见过的图) / 'new' = new_images 里没标过的新图
  3. Run 本文件, 结果自动出现在:
     C:\\IndustrialYOLO\\pred_download\\<MODE>\\
       pred_vis\\  模型画的线(红=股线, 绿=边框, 带置信度)
       labelme\\   LabelMe json(导入 labelme 人工微调)
       labels\\    后处理过的 YOLO-seg txt(平滑多边形, 可直接并入训练集)

注意: 本脚本必须在【本地 Python】下运行(它是从本机连 AutoDL 的桥),
      别用 PyCharm 的 AutoDL 远程解释器跑 —— 远程环境没有 paramiko 也没必要有。
      跑错了解释器会报 ModuleNotFoundError: No module named 'paramiko'。
"""
import os

# 项目默认解释器是 AutoDL 远程(没装 paramiko), 编辑器红线只是静态检查提示, 不影响运行;
# 本文件要用 _ssh_predict_local 配置(本地 Python)跑, 本地装了 paramiko。
# noinspection PyUnresolvedReferences
import paramiko

HOST, PORT, USER, PWD = 'connect.westc.seetacloud.com', 54372, 'root', 'FUK5ffk80ft2'
# AutoDL 控制台"实例开机"后如果 ssh 命令变了, 就把上面一行换成控制台最新的

MODE = 'val'     # 'val' = 验证集图; 'new' = 没标过的新图
CONF = 0.5       # 置信度阈值
PY = '/root/miniconda3/envs/industrialyolo/bin/python'   # 远程装了 ultralytics 的环境
REMOTE_SCRIPT = '/root/autodl-tmp/crimp/scripts/predict_yolo11_seg.py'  # 固定目录, 不依赖 PyCharm 的 /tmp 临时目录
LOCAL_SCRIPT = r'C:\IndustrialYOLO\predict_yolo11_seg.py'
REMOTE_IN = {
    'val': '/root/autodl-tmp/crimp/yolo_dataset/images/val',
    'new': '/root/autodl-tmp/crimp/new_images',
}[MODE]
REMOTE_OUT = f'/root/autodl-tmp/crimp/pred_output_{MODE}'
LOCAL_OUT = rf'C:\IndustrialYOLO\pred_download\{MODE}'


def main():
    if not os.path.isfile(LOCAL_SCRIPT):
        raise SystemExit('!! 本脚本要在本地 Windows 上跑(它是从本机连 AutoDL 的桥)。\n'
                         '   PyCharm: Run -> Edit Configurations, 把解释器换成本地 Python 再 Run。')
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, PORT, USER, PWD, timeout=15)
    sftp = c.open_sftp()

    # 1) 上传最新版 predict 脚本
    _, o, _ = c.exec_command(f'mkdir -p {os.path.dirname(REMOTE_SCRIPT)}', timeout=15)
    o.read()
    sftp.put(LOCAL_SCRIPT, REMOTE_SCRIPT)
    print(f'[1/5] 已上传 predict_yolo11_seg.py -> {REMOTE_SCRIPT}')

    # 2) 远程运行(输入目录/输出目录/置信度作为参数传入)
    # 先清空远程旧输出, 防止上次残留文件混进这次下载
    cmd = f'rm -rf {REMOTE_OUT} && {PY} {REMOTE_SCRIPT} {REMOTE_IN} {REMOTE_OUT} {CONF}'
    _, out, err = c.exec_command(cmd, timeout=600)
    tail = out.read().decode('utf-8', 'replace')
    err_tail = err.read().decode('utf-8', 'replace')
    print(f'[2/5] 远程推理输出:\n{tail.strip()}')
    if err_tail.strip():
        print(f'[!] stderr 尾部: {err_tail.strip()[-800:]}')

    # 3) 预测图下载回本地
    vis_local = os.path.join(LOCAL_OUT, 'pred_vis')
    os.makedirs(vis_local, exist_ok=True)
    try:
        names = sftp.listdir(f'{REMOTE_OUT}/pred_vis')
    except IOError:
        names = []
    n_vis = 0
    for fn in sorted(names):
        if fn.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            sftp.get(f'{REMOTE_OUT}/pred_vis/{fn}', os.path.join(vis_local, fn))
            n_vis += 1
    print(f'[3/5] 预测图 {n_vis} 张已下载到 {vis_local}')

    # 4) LabelMe json 也下载回来
    lm_local = os.path.join(LOCAL_OUT, 'labelme')
    os.makedirs(lm_local, exist_ok=True)
    try:
        names = sftp.listdir(f'{REMOTE_OUT}/labelme')
    except IOError:
        names = []
    n_lm = 0
    for fn in sorted(names):
        if fn.endswith('.json'):
            sftp.get(f'{REMOTE_OUT}/labelme/{fn}', os.path.join(lm_local, fn))
            n_lm += 1
    print(f'[4/5] LabelMe json {n_lm} 个已下载到 {lm_local}')

    # 5) 后处理过的 YOLO-seg txt 也下载回来
    seg_local = os.path.join(LOCAL_OUT, 'labels')
    os.makedirs(seg_local, exist_ok=True)
    try:
        names = sftp.listdir(f'{REMOTE_OUT}/labels')
    except IOError:
        names = []
    n_seg = 0
    for fn in sorted(names):
        if fn.endswith('.txt'):
            sftp.get(f'{REMOTE_OUT}/labels/{fn}', os.path.join(seg_local, fn))
            n_seg += 1
    print(f'[5/5] 后处理过的 YOLO-seg txt {n_seg} 个已下载到 {seg_local}')

    # 6) 原始 mask 黑白图也下载回来(DUMP_MASKS=True 时才存在)
    dump_local = os.path.join(LOCAL_OUT, 'mask_dump')
    try:
        names = sftp.listdir(f'{REMOTE_OUT}/mask_dump')
    except IOError:
        names = []
    if names:
        os.makedirs(dump_local, exist_ok=True)
        n_dump = 0
        for fn in sorted(names):
            if fn.endswith('.png'):
                sftp.get(f'{REMOTE_OUT}/mask_dump/{fn}', os.path.join(dump_local, fn))
                n_dump += 1
        print(f'[6/6] 原始 mask 黑白图 {n_dump} 张已下载到 {dump_local}')

    sftp.close()
    c.close()
    print('完成! 打开上面本地文件夹看结果。')


if __name__ == '__main__':
    main()

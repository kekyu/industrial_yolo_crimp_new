# -*- coding: utf-8 -*-
"""把 predict 传到 AutoDL 跑一遍, 产出的图片/标注自动下载回本地 IndustrialYOLO。

用法(本地 PyCharm 直接 Run 本文件):
  1. 确认 AutoDL 实例已开机(关机时连不上; 开机后端口/密码变了就更新下面的连接信息)
  2. 改 MODE: 'val' = 验证集(训练时没见过的图) / 'new' = new_images 里没标过的新图
  3. Run 本文件, 结果自动出现在:
     C:\\IndustrialYOLO\\pred_download\\<MODE>\\
       pred_vis\\  模型画的线(红=股线, 绿=边框, 带置信度)
       labelme\\   LabelMe json(导入 labelme 人工微调)
       labels\\    后处理过的 YOLO-seg txt(平滑多边形, 可直接并入训练集)

  【降级】AutoDL 没开机 / 连不上时, 自动用本地 CPU(ONNX Runtime)跑同一套 predict,
     不需要手动改代码。前提: 本地有 C:\\IndustrialYOLO\\models\\best.onnx,
     以及 LOCAL_IN 目录里有原图。见 run_local()。

注意: 本脚本必须在【本地 Python】下运行(它是从本机连 AutoDL 的桥),
      别用 PyCharm 的 AutoDL 远程解释器跑 —— 远程环境没有 paramiko 也没必要有。
      跑错了解释器会报 ModuleNotFoundError: No module named 'paramiko'。
"""
import os
import sys

# 项目默认解释器是 AutoDL 远程(没装 paramiko), 编辑器红线只是静态检查提示, 不影响运行;
# 本文件要用 _ssh_predict_local 配置(本地 Python)跑, 本地装了 paramiko。
# noinspection PyUnresolvedReferences
import paramiko

# ============ 运行模式(只改这里) ============
# 自动探测 AutoDL 是否开机, 决定走远程 GPU 还是本地 CPU:
#   AUTO_DETECT = True   → 点运行按钮后先用 3 秒探一下 AutoDL, 开着就远程, 没开就本地
#   AUTO_DETECT = False  → 永远不连 AutoDL, 直接本地跑(纯离线模式)
AUTO_DETECT = True
PROBE_TIMEOUT = 3     # 探测 AutoDL 的超时(秒), 关机的机器 3 秒内必失败, 不用等 15 秒
# =========================================

# 连接信息从环境变量读取, 不要写进仓库
HOST = os.environ.get('AUTODL_HOST', '')
PORT = int(os.environ.get('AUTODL_PORT', '0') or 0)
USER = os.environ.get('AUTODL_USER', 'root')
PWD = os.environ.get('AUTODL_PWD', '')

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

# ---------- 本地 CPU 降级配置(AutoDL 连不上时用) ----------
# 权重: _ssh_export_onnx.py 从远程下载的 ONNX, CPU 用 ONNX Runtime 跑
LOCAL_WEIGHTS = r'C:\IndustrialYOLO\models\best.onnx'
# 本地原图目录: 把要测的图放这里(和远程 new_images 对应)
LOCAL_IN = {
    'val': r'C:\IndustrialYOLO\new_images',   # 验证图没下到本地时, 也用 new_images
    'new': r'C:\IndustrialYOLO\new_images',
}[MODE]
# CPU 比 GPU 慢, 默认关掉两段式 ROI 重推理(REFINE), 需要细轮廓再手动开
LOCAL_REFINE = False
# 本地推理 imgsz: 1024 在 CPU 上单图约 8~12s; 想快改 640(精度略降)
LOCAL_IMGSZ = 1024
# ------------------------------------------------------------

# ---------- 测量步骤(预测完自动接, 也可单独跑 measure_run.py) ----------
# True: 推理产出 labelme 后, 自动读 labels 算 Ch/Cw/αw, 标注图和数值表
#       输出到独立的 MEASURE_OUT(和预测文件夹 pred_download 分开)
# False: 只推理不测量
RUN_MEASURE = True
MEASURE_OUT = r'C:\IndustrialYOLO\measure_output'
# --------------------------------------------------------------------


def run_local():
    """AutoDL 连不上时的本地 CPU 降级: 用 ONNX Runtime 跑同一套 predict。
    输出直接落到 LOCAL_OUT(pred_download/<MODE>/), 结构和远程下载回来的完全一致。"""
    import importlib.util
    if not os.path.isfile(LOCAL_WEIGHTS):
        raise SystemExit(
            f'!! 降级失败: 本地找不到 ONNX 权重 {LOCAL_WEIGHTS}\n'
            f'   先让 AutoDL 开机跑一次 _ssh_export_onnx.py 把 best.onnx 下到本地, 或手动放一个 .onnx 到该路径。')
    os.makedirs(LOCAL_IN, exist_ok=True)
    imgs = [f for f in os.listdir(LOCAL_IN)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    if not imgs:
        raise SystemExit(
            f'!! 降级失败: 本地原图目录 {LOCAL_IN} 里没有图片。\n'
            f'   把要测的图放到这个目录里再跑(目录已自动创建)。')

    # 动态加载本地 predict 脚本(不依赖 sys.path), 然后覆盖 CPU 相关配置再调用
    spec = importlib.util.spec_from_file_location('predict_yolo11_seg', LOCAL_SCRIPT)
    pred = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pred)
    pred.REFINE = LOCAL_REFINE        # CPU 慢, 默认关两段式
    pred.IMGSZ = LOCAL_IMGSZ
    pred.DUMP_MASKS = False           # 本地调试用不上原始 mask, 关掉省空间
    # 清空旧输出, 只保留本次 new_images 的推理结果(和远程 rm -rf 行为一致),
    # 防止上次残留文件混进测量
    import shutil
    shutil.rmtree(LOCAL_OUT, ignore_errors=True)
    print(f'[local] AutoDL 连不上, 改用本地 CPU(ONNX Runtime)推理')
    print(f'[local] 权重: {LOCAL_WEIGHTS}')
    print(f'[local] 输入: {LOCAL_IN}({len(imgs)} 张), REFINE={LOCAL_REFINE}, imgsz={LOCAL_IMGSZ}')
    pred.main(input_dir=LOCAL_IN, output_dir=LOCAL_OUT,
              conf=CONF, weights=LOCAL_WEIGHTS)
    print(f'[local] 完成! 结果在 {LOCAL_OUT}')
    if RUN_MEASURE:
        run_measure_step()


def run_measure_step():
    """预测完接测量: 读 LOCAL_OUT/labelme 的 json, 用 pred_vis 做底图,
    算 Ch/Cw/αw, 标注图和 CSV 输出到独立的 MEASURE_OUT。"""
    import measure_run
    labelme_dir = os.path.join(LOCAL_OUT, 'labelme')
    predvis_dir = os.path.join(LOCAL_OUT, 'pred_vis')
    print('[measure] 读取预测 labels 计算 Ch/Cw/αw...')
    measure_run.run_measure(labelme_dir=labelme_dir,
                            image_dir=predvis_dir,
                            out_dir=MEASURE_OUT)


def autodl_reachable():
    """用短超时探测 AutoDL 是否开机可达。返回 True/False。
    关机的机器 TCP 连接会立即被拒绝或超时, 3 秒足够判断, 不用等 15 秒。"""
    probe = paramiko.SSHClient()
    probe.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        probe.connect(HOST, PORT, USER, PWD, timeout=PROBE_TIMEOUT,
                      banner_timeout=PROBE_TIMEOUT, auth_timeout=PROBE_TIMEOUT)
        probe.close()
        return True
    except Exception:
        try:
            probe.close()
        except Exception:
            pass
        return False


def main():
    if not os.path.isfile(LOCAL_SCRIPT):
        raise SystemExit('!! 本脚本要在本地 Windows 上跑(它是从本机连 AutoDL 的桥)。\n'
                         '   PyCharm: Run -> Edit Configurations, 把解释器换成本地 Python 再 Run。')

    # ---- 自动判断走远程还是本地 ----
    if AUTO_DETECT:
        print(f'[probe] 正在探测 AutoDL 是否开机(超时 {PROBE_TIMEOUT}s)...')
        if autodl_reachable():
            print('[probe] AutoDL 已开机, 走远程 GPU 推理')
        else:
            print('[probe] AutoDL 未开机 / 连不上, 走本地 CPU 推理')
            run_local()
            return
    else:
        print('[mode] AUTO_DETECT=False, 直接本地 CPU 推理')
        run_local()
        return

    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        c.connect(HOST, PORT, USER, PWD, timeout=15)
    except Exception as e:
        # 探测通过但正式连接失败(罕见, 比如探测后刚好关机) → 降级本地
        print(f'[!] 正式连接 AutoDL 失败({type(e).__name__}: {e}), 降级本地 CPU 推理...')
        c.close()
        run_local()
        return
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
    if RUN_MEASURE:
        run_measure_step()
    print('完成! 打开上面本地文件夹看结果。')


if __name__ == '__main__':
    main()

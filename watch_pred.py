# -*- coding: utf-8 -*-
"""watch_pred · 后台自动同步预测结果(无窗口, 开机自启)

作用: 每 30 秒看一眼远程 AutoDL, 发现新的预测结果(pred_vis/labelme/labels)
     就自动下载到本地 pred_download\, 你在 PyCharm 里 Run 完预测后什么都不用做,
     文件自己出现。mask_dump(诊断用原始 mask 黑白图)不同步, 保持本地干净。

日志: C:\\IndustrialYOLO\\watch_pred.log(超过 300KB 自动清空重写)
手动停止: 任务管理器里结束 pythonw.exe 进程, 或删掉开机启动里的 watch_pred.vbs
"""
import os
import sys
import time

# ==================== 配置区 ====================
# 连接信息从环境变量读取, 不要写进仓库
HOST = os.environ.get('AUTODL_HOST', '')
PORT = int(os.environ.get('AUTODL_PORT', '0') or 0)
USER = os.environ.get('AUTODL_USER', 'root')
PWD = os.environ.get('AUTODL_PWD', '')
POLL_SEC = 30            # 每隔多少秒检查一次远程
# 远程输出目录 -> 本地文件夹。PyCharm 直接 Run 的默认输出是 pred_output(等同 new)
REMOTE_MAP = {
    'pred_output_new': r'C:\IndustrialYOLO\pred_download\new',
    'pred_output':     r'C:\IndustrialYOLO\pred_download\new',
    'pred_output_val': r'C:\IndustrialYOLO\pred_download\val',
}
SUB_FILTERS = {          # 每个子文件夹只同步这些后缀的文件
    'pred_vis': ('.jpg', '.jpeg', '.png', '.bmp'),
    'labelme':  ('.json',),
    'labels':   ('.txt',),
}
REMOTE_ROOT = '/root/autodl-tmp/crimp'
LOCK_FILE = r'C:\IndustrialYOLO\watch_pred.lock'
LOG_FILE = r'C:\IndustrialYOLO\watch_pred.log'
# ================================================


def log(msg):
    line = f'{time.strftime("%m-%d %H:%M:%S")} {msg}'
    try:
        if os.path.isfile(LOG_FILE) and os.path.getsize(LOG_FILE) > 300 * 1024:
            os.remove(LOG_FILE)
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except OSError:
        pass
    print(line, flush=True)


def already_running():
    """单实例保护: 锁文件里的 PID 还活着就退出"""
    if os.path.isfile(LOCK_FILE):
        try:
            pid = int(open(LOCK_FILE).read().strip())
            os.kill(pid, 0)   # 进程存在则不抛异常
            return True
        except (ValueError, OSError):
            pass
    with open(LOCK_FILE, 'w') as f:
        f.write(str(os.getpid()))
    return False


def sync_once(sftp):
    n = 0
    for remote_name, local_root in REMOTE_MAP.items():
        remote_dir = f'{REMOTE_ROOT}/{remote_name}'
        for sub, exts in SUB_FILTERS.items():
            try:
                names = sftp.listdir(f'{remote_dir}/{sub}')
            except IOError:
                continue   # 目录还不存在(没跑过这种模式), 跳过
            local_dir = os.path.join(local_root, sub)
            os.makedirs(local_dir, exist_ok=True)
            for fn in sorted(names):
                if not fn.lower().endswith(exts):
                    continue
                local_path = os.path.join(local_dir, fn)
                remote_path = f'{remote_dir}/{sub}/{fn}'
                try:
                    r_mtime = sftp.stat(remote_path).st_mtime
                except IOError:
                    continue
                l_mtime = os.path.getmtime(local_path) if os.path.isfile(local_path) else 0
                if r_mtime > l_mtime:   # 远程更新过才下载(本地文件时间戳 = 远程时间戳, 不会重复下)
                    sftp.get(remote_path, local_path)
                    n += 1
                    log(f'下载 {remote_name}/{sub}/{fn}')
    return n


def main():
    if already_running():
        log('已有 watch_pred 在跑, 本次退出')
        return
    import paramiko
    log(f'后台同步已启动, 每 {POLL_SEC} 秒检查一次远程')
    offline_logged = False
    while True:
        c = paramiko.SSHClient()
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            c.connect(HOST, PORT, USER, PWD, timeout=10)
            sftp = c.open_sftp()
            n = sync_once(sftp)
            if n:
                log(f'本轮新下载 {n} 个文件')
            if offline_logged:
                log('重新连上远程')
                offline_logged = False
            sftp.close()
        except Exception as e:
            if not offline_logged:
                log(f'连不上远程({type(e).__name__}): {e}. AutoDL 实例可能关机了, 继续每 {POLL_SEC} 秒重试')
                offline_logged = True
        finally:
            c.close()
        time.sleep(POLL_SEC)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""crimpvision MCP · IndustrialYOLO 项目状态查询服务(只读)

暴露给 Claude Code 的两个工具:
  - pred_status():   预测/后台同步(watch_pred)状态
  - dataset_stats(): pred_download 数据集与标注统计

启动方式(由项目根目录 .mcp.json 配置, 无需手动运行):
  python mcp_server/server.py    # stdio 传输, mcp 2.x MCPServer

设计原则: 只读、无副作用、路径全部基于本文件位置(不依赖启动目录)。
"""
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

# Windows 下管道 stdout 默认 GBK, MCP 客户端按 UTF-8 解码会乱码, 必须强制 UTF-8
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("crimpvision")

ROOT = Path(__file__).resolve().parent.parent
PRED_DL = ROOT / "pred_download"
LOG_FILE = ROOT / "watch_pred.log"
LOCK_FILE = ROOT / "watch_pred.lock"
SUBSETS = ["new", "val"]
SUB_DIRS = ["pred_vis", "labelme", "labels"]
# 与 train_yolo11_seg.py / predict_yolo11_seg.py 的 CLASS_NAMES 保持一致
CLASS_NAMES = {0: "copper strands", 1: "crimp border"}


def _pid_alive(pid: int) -> bool:
    """Windows 下 os.kill(pid, 0) 会抛 WinError 87(参数错误), 用它查存活不可靠,
    改用 tasklist 查询; 非 Windows 或无 tasklist 时返回 False。"""
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        return f'"{pid}"' in out
    except (OSError, subprocess.SubprocessError):
        return False


def _dir_stats(path: Path) -> dict:
    """某子集目录(pred_download/new 等)的文件计数与最新时间"""
    info = {}
    for sub in SUB_DIRS:
        d = path / sub
        if d.is_dir():
            files = [p for p in d.iterdir() if p.is_file()]
            info[sub] = {
                "count": len(files),
                "latest_mtime": max((p.stat().st_mtime for p in files), default=None),
            }
        else:
            info[sub] = {"count": 0, "latest_mtime": None}
    return info


@mcp.tool()
def pred_status() -> dict:
    """查询预测状态: watch_pred 后台同步进程是否存活、日志最近事件、
    最近一次成功同步、pred_download 各子集文件数与最新文件时间。"""
    # 同步进程是否存活(与 watch_pred.py 的锁机制一致)
    pid = None
    alive = False
    if LOCK_FILE.is_file():
        try:
            pid = int(LOCK_FILE.read_text().strip())
            try:
                os.kill(pid, 0)  # POSIX 语义: 进程存在则不抛异常
                alive = True
            except (ValueError, OSError):
                alive = _pid_alive(pid)  # Windows WinError 87 回退到 tasklist
        except ValueError:
            pass

    # 日志最近事件(最多 20 行)
    tail = []
    last_sync = None
    last_error = None
    if LOG_FILE.is_file():
        lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = lines[-20:]
        for line in reversed(lines):
            if "本轮新下载" in line:
                last_sync = line
                break
        for line in reversed(lines):
            if "连不上" in line:
                last_error = line
                break

    subsets = {}
    for name in SUBSETS:
        d = PRED_DL / name
        subsets[name] = _dir_stats(d) if d.is_dir() else None

    return {
        "sync_process": {"pid": pid, "alive": alive},
        "log_tail": tail,
        "last_sync": last_sync,
        "last_error": last_error,
        "subsets": subsets,
    }


@mcp.tool()
def dataset_stats(dir: str = "") -> dict:
    """统计数据集与标注: 各子集 vis 图/labelme json/labels txt 数量、
    类别分布(解析 labels txt 首字段, 0=copper strands 1=crimp border)、
    空标注文件数、每图平均实例数。

    dir: 可选, 统计目录, 默认 pred_download; 传入的应是包含 new/val 子集的目录。"""
    base = Path(dir) if dir else PRED_DL
    result = {"base_dir": str(base), "subsets": {}}
    for name in SUBSETS:
        d = base / name
        if not d.is_dir():
            result["subsets"][name] = None
            continue
        counts = _dir_stats(d)
        label_dir = d / "labels"
        class_counter = Counter()
        per_image = []
        empty = 0
        if label_dir.is_dir():
            for f in sorted(label_dir.glob("*.txt")):
                lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
                inst = [int(l.split()[0]) for l in lines if l.strip()]
                if not inst:
                    empty += 1
                per_image.append(len(inst))
                class_counter.update(inst)
        total = sum(class_counter.values())
        result["subsets"][name] = {
            "files": counts,
            "classes": {
                str(cid): {"count": class_counter[cid], "name": CLASS_NAMES.get(cid, f"class {cid}")}
                for cid in sorted(class_counter)
            },
            "total_instances": total,
            "empty_label_files": empty,
            "avg_instances_per_image": round(total / len(per_image), 2) if per_image else 0,
        }
    return result


if __name__ == "__main__":
    mcp.run()

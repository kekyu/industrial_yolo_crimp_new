# -*- coding: utf-8 -*-
"""
data_loader.py — Labelme JSON 数据解析模块（第一步：数据解析）

职责（CLAUDE.md §2 数据格式说明）：
    1. 读取 data/ 目录下的 Labelme JSON 标注文件
    2. 提取 crimp_border（外轮廓）与 copper_strands（内轮廓）的多边形点集
    3. 转换为 NumPy 数组：形状 Nx2，dtype float32，供后续几何管线使用

设计约定：
    - 本模块只负责"提取"，不做任何几何变换（点序统一、摆正等属于几何管线第 0 步）
    - 每个 JSON 必须同时包含两个必需标注，缺失即抛异常，保证下游输入完整
    - 同 label 出现多个 shape 时，取点数最多的一个（标注冗余时的保守策略）
    - 点集可能首尾重复（Labelme 闭合多边形常见），保持原样输出，由几何管线统一清理

Labelme JSON 关键结构：
    {
      "shapes": [
        {
          "label": "crimp_border",      # 形状类别名
          "points": [[x1, y1], ...],    # 多边形顶点（图像像素坐标，y 向下）
          "shape_type": "polygon",      # 本阶段只处理 polygon
          ...
        },
        ...
      ],
      "imagePath": "...", "imageWidth": ..., "imageHeight": ...
    }
"""

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# 两个必需 label 的规范名称（CLAUDE.md §2）
LABEL_BORDER = "crimp_border"       # 外轮廓：端子的外部边界
LABEL_STRANDS = "copper_strands"    # 内轮廓：内部导体区域
REQUIRED_LABELS = (LABEL_BORDER, LABEL_STRANDS)

# label 别名表（规范名 → 全部可接受写法）。
# 真实标注数据实测存在以下命名差异（2026-09 用户原始数据审计发现）：
#   - 主流写法为空格命名："crimp border" / "copper strands"
#   - 个别文件内轮廓误标为 "copper border"（疑似标注笔误，按内轮廓处理）
# 匹配到非规范别名时 load_contours 会发出警告，提醒人工核对标注。
LABEL_ALIASES: Dict[str, Tuple[str, ...]] = {
    LABEL_BORDER: (LABEL_BORDER, "crimp border"),
    LABEL_STRANDS: (LABEL_STRANDS, "copper strands", "copper border"),
}


def read_json_file(json_path) -> dict:
    """
    读取并解析 Labelme JSON 文件。

    参数:
        json_path: JSON 文件路径（str 或 Path）
    返回:
        解析后的 dict（原始 JSON 内容）
    异常:
        FileNotFoundError: 文件不存在
        ValueError: JSON 解析失败，或缺少 shapes 字段（不是有效的 Labelme 标注文件）
    """
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"JSON 文件不存在: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON 解析失败: {path} ({e})") from e
    if not isinstance(data, dict) or "shapes" not in data:
        raise ValueError(f"缺少 shapes 字段，不是有效的 Labelme 标注文件: {path}")
    return data


def extract_points(shapes: List[dict], label: str) -> Optional[np.ndarray]:
    """
    从 shapes 列表中提取指定 label 的多边形点集。

    参数:
        shapes: Labelme JSON 的 shapes 数组（list[dict]）
        label:  要提取的类别规范名（"crimp_border" 或 "copper_strands"），
                其别名（如 "crimp border"）也一并匹配，见 LABEL_ALIASES
    返回:
        Nx2 float32 NumPy 数组；该 label（含别名）不存在时返回 None
    异常:
        ValueError: 点集形状非法（非 Nx2）
    """
    aliases = LABEL_ALIASES.get(label, (label,))
    candidates = [s["points"] for s in shapes if s.get("label") in aliases]
    if not candidates:
        return None
    # 同 label 多个 shape 时取点数最多的（CLAUDE.md 约定每图各一个，此处为冗余容错）
    best = max(candidates, key=len)
    pts = np.asarray(best, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"label '{label}' 的点集形状非法: {pts.shape}（应为 Nx2）")
    return pts


def _matched_label(shapes: List[dict], label: str) -> Optional[str]:
    """返回 shapes 中实际匹配到指定规范名（含别名）的 label 原文，未匹配返回 None。"""
    for s in shapes:
        if s.get("label") in LABEL_ALIASES.get(label, (label,)):
            return s["label"]
    return None


def load_contours(json_path) -> Tuple[np.ndarray, np.ndarray]:
    """
    读取单个 Labelme JSON，返回两个轮廓点集。

    参数:
        json_path: JSON 文件路径
    返回:
        (crimp_border 点集, copper_strands 点集)
        均为 Nx2 float32 NumPy 数组（图像像素坐标，y 向下）
    异常:
        FileNotFoundError: 文件不存在
        ValueError: 缺少必需标注（说明缺失哪个 label）
    """
    data = read_json_file(json_path)
    shapes = data["shapes"]
    outer = extract_points(shapes, LABEL_BORDER)
    inner = extract_points(shapes, LABEL_STRANDS)
    # 两个必需标注缺一不可（CLAUDE.md §2：每张图对应两个关键多边形）
    missing = [name for name, pts in zip(REQUIRED_LABELS, (outer, inner)) if pts is None]
    if missing:
        raise ValueError(f"{Path(json_path).name} 缺少必需标注: {', '.join(missing)}")
    # 非规范别名提示：标注拼写与 CLAUDE.md §2 规范名不一致时警告，提醒人工核对
    for canonical in REQUIRED_LABELS:
        actual = _matched_label(shapes, canonical)
        if actual is not None and actual != canonical:
            warnings.warn(
                f"{Path(json_path).name}: 标注 label '{actual}' 不是规范名 '{canonical}'"
                f"（按别名兼容处理，请核对标注是否正确）",
                UserWarning, stacklevel=2,
            )
    return outer, inner


def read_embedded_image(json_path) -> Optional[np.ndarray]:
    """
    读取 Labelme JSON 内嵌的 imageData（base64 编码原图），解码为 BGR 图。

    参数:
        json_path: JSON 文件路径
    返回:
        HxWx3 BGR uint8 图；JSON 未内嵌 imageData 或解码失败时返回 None
        （Labelme 保存时可选内嵌原图，用于可视化叠加、方便肉眼核验标注与算法结果）
    """
    import base64

    import cv2

    data = read_json_file(json_path)
    b64 = data.get("imageData")
    if not b64:
        return None
    try:
        buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def load_all(data_dir) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], List[str]]:
    """
    批量读取 data_dir 下所有 Labelme JSON 文件。

    参数:
        data_dir: 存放 JSON 的目录路径
    返回:
        (results, errors)
        results: {json 文件名: (crimp_border 点集, copper_strands 点集)}，仅含解析成功的文件
        errors:  解析失败信息列表，格式 "文件名: 错误原因"（单个文件失败不中断整体）
    """
    results: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    errors: List[str] = []
    data_path = Path(data_dir)
    if not data_path.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {data_path}")
    for json_file in sorted(data_path.glob("*.json")):
        try:
            results[json_file.name] = load_contours(json_file)
        except (FileNotFoundError, ValueError) as e:
            errors.append(f"{json_file.name}: {e}")
    return results, errors

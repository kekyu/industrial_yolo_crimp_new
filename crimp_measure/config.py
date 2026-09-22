# -*- coding: utf-8 -*-
"""集中定义路径、类别名和默认参数。改数据位置只改这个文件。"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# 数据目录。打包给别人时，把数据放进项目内的 data\ 文件夹即可，一行都不用改；
# 本机没有 data\ 就回退到下面这个绝对路径（本机现有数据的实际位置）。
_BUNDLED_DATA = PROJECT_DIR / "data"
DATA_DIR = _BUNDLED_DATA if _BUNDLED_DATA.is_dir() else Path(r"E:\yolo\new")
LABELME_DIR = DATA_DIR / "labelme"
LABELS_DIR = DATA_DIR / "labels"
IMAGE_DIR = DATA_DIR / "pred_vis"
OUT_DIR = PROJECT_DIR / "out"

# 类别
CRIMP_LABEL = "crimp border"
STRANDS_LABEL = "copper strands"
# YOLO txt 里的 class_id 映射，实测确认：1 = crimp border，0 = copper strands
CRIMP_CLASS_ID = 1
CLASS_ID_TO_LABEL = {1: CRIMP_LABEL, 0: STRANDS_LABEL}

# 本批图统一 1027 x 770。txt 输入且找不到同名 labelme JSON 时用这个兜底。
# 设为 None 则退化为报 missing_image_size，不再兜底。
DEFAULT_IMAGE_SIZE = (1027, 770)

# 像素到毫米的换算系数（mm/px）。None = 不换算，只输出像素。
DEFAULT_SCALE = None

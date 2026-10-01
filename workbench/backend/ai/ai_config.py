# -*- coding: utf-8 -*-
"""AI 报告 + Agent 模块的集中配置。

替代 yolo 项目的 config.py，只保留 AI 相关的部分（路径、LLM 接口）。
环境变量优先；没有则从同目录的 local.env 读（该文件在 .gitignore 里，不进仓库）。
"""
import os
from pathlib import Path

AI_DIR = Path(__file__).resolve().parent                  # workbench/backend/ai
BACKEND_DIR = AI_DIR.parent                                # workbench/backend
WORKBENCH_DIR = BACKEND_DIR.parent                         # workbench
PROJECT = WORKBENCH_DIR.parent                             # IndustrialYOLO

# 数据目录：SQLite 数据库 + 报告产物落这里
DATA_DIR = WORKBENCH_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 限值文件（示例值，上线前替换）
LIMITS_PATH = AI_DIR / "limits.json"

# AI 报告产物名
AI_REPORT_MD = "ai_report.md"
AI_REPORT_JSON = "ai_report.json"

# 本机私有密钥文件（.gitignore 里）
LOCAL_ENV_PATH = AI_DIR / "local.env"


def _load_local_env(path=LOCAL_ENV_PATH):
    """把 local.env 读进 os.environ。文件不存在就跳过。"""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_local_env()

# 大模型接口（OpenAI 兼容，DeepSeek）
LLM_BASE_URL = os.environ.get("CRIMP_LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_API_KEY = (os.environ.get("CRIMP_LLM_API_KEY")
               or os.environ.get("DEEPSEEK_API_KEY", ""))
LLM_MODEL = os.environ.get("CRIMP_LLM_MODEL", "deepseek-chat")
LLM_TIMEOUT = float(os.environ.get("CRIMP_LLM_TIMEOUT", "30"))

# 规格书识别（Qwen 视觉，OpenAI 兼容，ModelScope）
QWEN_BASE_URL = os.environ.get("CRIMP_QWEN_BASE_URL",
                               "https://api-inference.modelscope.cn/v1")
QWEN_API_KEY = os.environ.get("CRIMP_QWEN_API_KEY", "")
QWEN_MODEL = os.environ.get("CRIMP_QWEN_MODEL", "Qwen/Qwen3.5-35B-A3B")
QWEN_TIMEOUT = float(os.environ.get("CRIMP_QWEN_TIMEOUT", "120"))

# B4 VLM 复核二诊：外部视觉 API 的服务端总开关，默认关闭。
# 必须在 local.env 显式写 CRIMP_VLM_SECOND_OPINION=1 才允许联网二诊；
# 前端另有一层手动开关（默认关），两层同时打开才会发图给外部模型。
VLM_SECOND_OPINION_ENABLED = (
    os.environ.get("CRIMP_VLM_SECOND_OPINION", "").strip().lower()
    in ("1", "true", "yes", "on"))
# 二诊默认复用 Qwen 视觉模型，可用 CRIMP_VLM_MODEL 单独指定（如 Qwen2.5-VL 系列）
VLM_MODEL = os.environ.get("CRIMP_VLM_MODEL", QWEN_MODEL)

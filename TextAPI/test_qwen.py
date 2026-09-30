from openai import OpenAI
import base64
import os
from pathlib import Path

# =========================
# 1. Qwen API
# =========================
# 密钥/端点统一读 workbench/backend/ai/local.env（已在 .gitignore 里），
# 与后端 rulecard.py 用同一份配置；环境变量优先。
# local.env 里需要:
#   CRIMP_QWEN_BASE_URL=https://api-inference.modelscope.cn/v1
#   CRIMP_QWEN_API_KEY=ms-xxxx
#   CRIMP_QWEN_MODEL=Qwen/Qwen3.5-35B-A3B

_ENV_FILE = Path(__file__).resolve().parent.parent / "workbench" / "backend" / "ai" / "local.env"


def _load_env_file(path):
    """极简 .env 解析: KEY=VALUE 一行一对, # 开头注释, 不覆盖已有环境变量。"""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_load_env_file(_ENV_FILE)

_qwen_key = os.environ.get("CRIMP_QWEN_API_KEY", "")
if not _qwen_key:
    raise SystemExit(
        "未配置 CRIMP_QWEN_API_KEY。\n"
        "请写进 %s（或先设环境变量）后再运行本脚本。" % _ENV_FILE)

client = OpenAI(
    base_url=os.environ.get("CRIMP_QWEN_BASE_URL",
                            "https://api-inference.modelscope.cn/v1"),
    api_key=_qwen_key
)
_qwen_model = os.environ.get("CRIMP_QWEN_MODEL", "Qwen/Qwen3.5-35B-A3B")

# =========================
# 2. 读取自己的规格书图片
# =========================

image_path = r"C:\Users\Leona keke\Downloads\ChatGPT Image Sep 30, 2026, 09_43_43 PM.png"

with open(image_path, "rb") as f:
    image_data = base64.b64encode(f.read()).decode("utf-8")

# 根据图片格式修改
image_url = f"data:image/png;base64,{image_data}"

# =========================
# 3. 让 Qwen 分析规格书
# =========================

prompt = """
你现在是汽车线束压接端子规格书的数据提取助手。

请分析这张规格书图片，重点识别规格表中的以下信息：

1. Article / 端子型号
2. Base Thickness / Material Thickness
3. Ch
4. Cw
5. La
6. αW / alphaW
7. 每个参数对应的单位
8. 每个参数对应的公差、最小值和最大值

如果规格书使用“目标值 ± 公差”的形式，例如：

2.00 ± 0.10 mm

请计算：

min = 1.90
max = 2.10

如果规格书直接给出：

< 30°

则表示：

max = 30

特别注意：
- 必须根据图片中的实际内容提取。
- 不要猜测图片中没有出现的数据。
- 如果某个参数没有找到，请填写 null。
- 保留原始单位。
- 注意小数点、±符号和角度符号。
- 请识别表格中参数名称和数值之间的对应关系。

最后请严格按照下面的 JSON 格式输出，不要输出额外解释：

{
    "article": null,
    "rules": {
        "BaseThickness": {
            "value": null,
            "unit": "mm"
        },
        "Ch": {
            "min": null,
            "max": null,
            "unit": "mm"
        },
        "Cw": {
            "min": null,
            "max": null,
            "unit": "mm"
        },
        "La": {
            "min": null,
            "max": null,
            "unit": "mm"
        },
        "alphaW": {
            "max": null,
            "unit": "deg"
        }
    }
}
"""

# =========================
# 4. 调用 Qwen
# =========================

response = client.chat.completions.create(
    model=_qwen_model,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_url
                    }
                }
            ]
        }
    ],
    stream=True
)

# =========================
# 5. 输出结果
# =========================

print("\n========== Qwen 规格书识别结果 ==========\n")

for chunk in response:
    if chunk.choices:
        content = chunk.choices[0].delta.content
        if content:
            print(content, end="", flush=True)

print("\n\n========================================")
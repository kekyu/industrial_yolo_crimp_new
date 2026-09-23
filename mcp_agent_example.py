# -*- coding: utf-8 -*-
"""多 agent 最小示例: MCP 查数据(本地 agent) → Claude 总结(云端 agent)

演示怎么把 crimpvision MCP 服务接进"自己的多 agent 程序":
  第 1 步  本地数据 agent —— 启动 mcp_server/server.py,问它要预测状态和数据集统计
  第 2 步  云端总结 agent —— 把查到的数据发给 Claude,让它用中文总结

运行:
  python mcp_agent_example.py

依赖:
  第 1 步只需要已安装的 mcp 包(项目 MCP 服务就是用它写的)
  第 2 步需要:  pip install anthropic  并设置环境变量 ANTHROPIC_API_KEY
  没有 API 密钥也不影响第 1 步 —— 脚本会照常打印查到的数据,然后提示跳过总结。
"""
import asyncio
import json
import os
import sys
from pathlib import Path

# 与 server.py 同样的处理: Windows 管道/终端默认 GBK,强制 UTF-8 避免中文乱码
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

from mcp import ClientSession, stdio_client

# 服务端路径基于本文件位置,不依赖启动目录(与 server.py 同一原则)
SERVER = str(Path(__file__).resolve().parent / "mcp_server" / "server.py")


def tool_data(result) -> dict:
    """把 MCP 工具返回结果取成 dict(mcp 2.x 优先 structured_content,没有就解析文本)"""
    sc = getattr(result, "structured_content", None)
    if sc is not None:
        return sc
    text = "".join(getattr(b, "text", "") for b in getattr(result, "content", []))
    return json.loads(text) if text else {}


async def main() -> None:
    # ---- 第 1 个 agent: 本地 crimpvision MCP 服务,"在这里查找数据" ----
    params = {"command": "python", "args": [SERVER]}
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            status = await session.call_tool("pred_status", {})
            stats = await session.call_tool("dataset_stats", {})

    data = {"预测状态": tool_data(status), "数据集统计": tool_data(stats)}
    print("=== 第 1 步: 本地 MCP agent 查到的数据 ===")
    print(json.dumps(data, ensure_ascii=False, indent=2))

    # ---- 第 2 个 agent: Claude,负责"总结数据" ----
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\n=== 第 2 步: 跳过 ===")
        print("没有 ANTHROPIC_API_KEY。第 1 步不需要任何密钥;")
        print("要开第 2 步: pip install anthropic 并设置 ANTHROPIC_API_KEY 环境变量。")
        return

    from anthropic import Anthropic  # 延迟导入: 没装也不影响第 1 步

    prompt = (
        "下面是 MCP 服务查到的工业质检项目数据(JSON)。"
        "用中文总结成 3 句话,第一句说预测同步状态,第二句说数据集规模,第三句说一句建议:\n"
        + json.dumps(data, ensure_ascii=False)
    )
    response = Anthropic().messages.create(
        model="claude-opus-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    print("\n=== 第 2 步: Claude 的总结 ===")
    for block in response.content:
        if block.type == "text":
            print(block.text)


if __name__ == "__main__":
    asyncio.run(main())

# CrimpVision · 压接端子质量检测工作台

> 拍一张压接端子切片照片，自动测五项关键尺寸并给出可追溯的合格判定。

面向质检员/工艺工程师的本地化检测工具：YOLO11 实例分割检出压接轮廓，几何算法测量 Ch / Cw / αw / La / Bt 五项指标，规则引擎按型号限值直出结构化判定卡，AI 只做解释与二诊建议、不改判定结论。

## 1. 它解决什么问题

| 项 | 内容 |
|---|---|
| 给谁用 | 线束厂的质检员、压接工艺工程师 |
| 在什么场景 | 产线抽检/来料检验时，对压接端子显微切片照片做尺寸判定 |
| 解决什么 | 人工卡尺测量慢且依赖经验；本系统拍照即测，判定依据（用了哪个限值、哪路证据）全部留档可回读 |
| 明确不做什么 | 不做在线实时控制、不做最终放行决定（报告注明"最终以人工复核为准"） |

## 2. 核心功能

| 功能 | 当前状态 | 一句话说明 |
|---|---|---|
| 单图检测 | 已实现 | 上传切片图，ONNX 本地推理出轮廓 + 五项测量值 + 判定卡 |
| 轮廓编辑重测 | 已实现 | 拖点/插点/删点改轮廓，纯几何实时重测，支持撤销 |
| 批量检测入库 | 已实现 | 填文件夹跑批，结果写 SQLite，原图另存 originals/ |
| 判定卡 + 证据卡 | 已实现 | verdict/risk_level 由规则引擎直出，E1–E5 证据可展开回读 |
| 批次诊断报告 | 已实现 | 一键生成 Markdown/PDF 报告，含试样缩略图、批次趋势与知识条款 |
| AI 问答 / 二诊 | 部分实现 | 依赖外部 LLM（DeepSeek/Qwen），无密钥时自动降级、不影响判定 |
| 回归测试台 | 已实现 | 10 例固定回归 + 结论词护栏，防 AI 改坏判定 |

## 3. 10 分钟快速复现

### 路线 A：完整模式（含 AI 问答/报告润色）

```bash
# 1. 拉代码
git clone https://github.com/kekyu/industrial_yolo_crimp.git
cd industrial_yolo_crimp

# 2. 装后端依赖（Python 3.14 实测，建议 3.11+）
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 3. 配密钥（可选，不配走路线 B 的降级能力）
copy .env.example workbench\backend\ai\local.env
# 用编辑器打开 local.env，填入 CRIMP_LLM_API_KEY / CRIMP_QWEN_API_KEY

# 4. 构建前端（Node 24 实测，建议 20+）
cd workbench\frontend
npm install
npm run build
cd ..\..

# 5. 启动
.venv\Scripts\python.exe -m uvicorn workbench.backend.app:app --port 8765
# 或直接双击 workbench\run_workbench.bat
```

期望结果：浏览器打开 `http://127.0.0.1:8765`，顶栏状态灯为绿（模型就绪）。

### 路线 B：最小可跑模式（无密钥 / 无外网）

模型权重 `models/best.onnx` 已随仓库提交，检测、测量、判定、回归全部是本地功能：

```bash
git clone https://github.com/kekyu/industrial_yolo_crimp.git
cd industrial_yolo_crimp
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd workbench\frontend && npm install && npm run build && cd ..\..
.venv\Scripts\python.exe -m uvicorn workbench.backend.app:app --port 8765
```

降级后的能力：检测/测量/判定/报告/回归全部可用；AI 问答提示服务未配置，视觉二诊开关置灰，报告"成因建议"段落走本地模板。不会出现白屏或崩溃。

## 4. 环境与依赖

| 软件 | 要求版本 | 检查命令 | 我实测的版本 |
|---|---|---|---|
| Python | ≥ 3.11（3.14 实测） | `python --version` | 3.14.3 |
| Node.js | ≥ 20 | `node --version` | 24.12.0 |
| 浏览器 | Chrome / Edge 近期版本 | — | Edge |

依赖清单：后端见 `requirements.txt`（已锁定），前端见 `workbench/frontend/package-lock.json`（已提交）。

## 5. 环境变量

模板见仓库根目录 `.env.example`，复制为 `workbench/backend/ai/local.env` 后填值。

| 变量名 | 是否必填 | 作用 | 不填会怎样 |
|---|---|---|---|
| `CRIMP_LLM_API_KEY` | 可选 | DeepSeek 语言模型（AI 问答、报告润色） | AI 问答不可用，判定不受影响 |
| `CRIMP_QWEN_API_KEY` | 可选 | Qwen 视觉模型（规格书识别） | 规格书建档不可用 |
| `CRIMP_VLM_SECOND_OPINION` | 可选 | 外部视觉二诊服务端总开关，填 `1` 开启 | 二诊只能走本地规则，不联网发图 |

## 6. 复现实测记录

干净机器（未装过本项目）的完整记录在提交包 `03_复现指南/10分钟实测记录.md`，与本节命令一一对应。

本项目环境变量全部可选（不填自动降级），数据库首次启动自动创建，因此没有「配环境变量」「初始化数据」两个独立步骤。

| 项 | 内容 |
|---|---|
| 测试人 | 本人 |
| 机器 | 待实测（全新虚拟机，CPU / 内存 / 系统版本随记录同填） |
| 是否首次 | 从未安装过本项目 |
| 测试日期 | 待实测 |
| 总耗时 | 待实测（须在 10 分钟内，超出请如实写并说明原因） |

| 步骤 | 命令 | 实测耗时 | 备注（卡在哪） |
|---|---|---|---|
| 1. 装环境 | `winget install --id Git.Git -e`；`winget install --id Python.Python.3.14 -e`；`winget install --id OpenJS.NodeJS.LTS -e` | 待实测 | 装完必须重开终端，否则 PATH 未生效 |
| 2. 拉代码 | `git clone https://github.com/kekyu/industrial_yolo_crimp.git` | 待实测 | |
| 3. 建虚拟环境 | `cd industrial_yolo_crimp; python -m venv .venv` | 待实测 | PowerShell 默认执行策略会拦截 `activate`，改用 `.venv\Scripts\python.exe` |
| 4. 装后端依赖 | `.venv\Scripts\python.exe -m pip install -r requirements.txt` | 待实测 | 首次联网下载，主要耗时在这里 |
| 5. 前端安装与构建 | `cd workbench\frontend; npm install; npm run build` | 待实测 | 漏掉构建则首页白屏 |
| 6. 启动 | `.venv\Scripts\python.exe -m uvicorn workbench.backend.app:app --port 8765` | 待实测 | 到终端打印监听地址为止 |
| 7. 打开页面 | 浏览器访问 `http://127.0.0.1:8765` | 待实测 | 顶栏状态灯转为绿色（模型就绪） |

## 7. 验收清单（跑起来该看到什么）

- [ ] 服务启动，终端无报错 → 期望看到：`模型就绪` 与 `AI 数据库就绪` 日志
- [ ] 打开首页 → 期望看到：CrimpVision 工作台，左侧导航含单图/批量/历史/数据/追溯/回归
- [ ] 单图检测 → 操作：上传一张压接切片图；期望：出轮廓叠图 + Ch/Cw/αw/La/Bt 数值 + 判定卡
- [ ] 降级场景 → 操作：不配任何密钥直接启动；期望：AI 问答给出"未配置"提示，判定照常
- [ ] 数据留痕 → 期望：批量检测后在"历史"页看到批次记录，可一键生成 PDF 报告

## 8. 排错 FAQ

**Q：双击 run_workbench.bat 提示"找不到 models\best.onnx"**
- 原因：模型权重文件缺失或被移动
- 解决：确认仓库根目录 `models/best.onnx` 存在；该文件随仓库提交，clone 完整即可

**Q：后端窗口报"模型加载失败"但文件存在**
- 原因：onnxruntime 版本与模型 opset 不匹配
- 解决：`pip install onnxruntime==1.30.0`，与 requirements.txt 锁定版本一致

**Q：前端页面打开是 404 或空白**
- 原因：`workbench/frontend/dist` 未构建
- 解决：`cd workbench/frontend && npm install && npm run build`，再刷新页面

**Q：PDF 报告在弹窗里空白**
- 原因：早期版本 `FileResponse` 默认 `attachment` 会让浏览器下载而非内嵌渲染（已修复为 `inline`）
- 解决：更新到最新提交；若仍空白，点"下载 PDF"用本地阅读器打开核对

## 9. AI 协同说明

| 项 | 内容 |
|---|---|
| 使用的工具 | Trae（Claude / Kimi 模型）、DeepSeek、Qwen |
| 怎么用的 | 任务由人拆解，AI 生成初版代码，人审查后逐处修改；判定逻辑（限值应用、漂移口径）一律由规则引擎直出，AI 只做解释 |
| 对话记录 | 原始记录存 `docs/ai_logs/`；整理后的快照见提交包 `02_AI对话快照/` |
| 人工把关 | 报告正文所有数字经 Locked book 逐位校验；AI 输出不得回写 Pass/Fail 字段；105 项 pytest 全绿才合并 |

## 10. 目录结构

```text
IndustrialYOLO/
├── workbench/            # 检测工作台（FastAPI 后端 + Vue3 前端）
│   ├── backend/          # 推理引擎、AI 模块、Agent（判定/证据/报告/回归）
│   └── frontend/         # Vue3 + Element Plus 前端
├── models/best.onnx      # YOLO11-seg 模型权重（已随仓库提交）
├── crimp_measure/        # Ch/Cw 批处理测量库
├── supporting_angle/     # 支撑角 αw 纯几何算法
├── TextAPI/              # 规格书 rule card
└── docs/                 # 设计文档与 AI 协同留痕
```

## 11. 已知限制

| 限制 | 影响 | 后续打算 |
|---|---|---|
| 模型针对特定端子品类训练 | 换品类需补充标注重训 | 会补 |
| 报告"成因建议"依赖外部 LLM | 无密钥时建议段落走本地模板，深度有限 | 不会改（降级是设计行为） |
| 历史批次（入库逻辑更新前）无原图存档 | 旧批次的 PDF 报告图片位显示"无图片"占位 | 新批次已修复，旧批次不补救 |

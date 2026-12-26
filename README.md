# CrimpVision · 压接端子质量检测工作台

> 拍一张压接端子切片照片，自动测五项关键尺寸并给出可追溯的合格判定。

面向质检员/工艺工程师的本地化检测工具：YOLO11 实例分割检出压接轮廓，几何算法测量 Ch / Cw / αw / La / Bt 五项指标，规则引擎按型号限值直出结构化判定卡，AI 只做解释与二诊建议、不改判定结论。

> **⚠️ 使用与保密声明**
> 本仓库为 2026 年「传智杯」Vibecoding 赛道参赛作品，公开仅用于赛事评审。代码、文档、模型权重与图片素材均不得商用、不得转载、不得二次分发，引用请先联系作者。
> 仓库内的端子切片样本与标注来自前公司客户提供的测试资料，**仅用于本项目的技术验证**。资料已做脱敏：文件名与样本名统一改为匿名编号，去除客户名称、真实料号、订单号、生产批次号与人员信息；文档、截图、报告中的料号、规格限值与检测数值均为例示，不代表任何真实在产产品。**该测试资料的版权归原权利人所有，请勿外传或用于本作品以外的任何用途。**
> 仓库不含任何密钥：`local.env`、`.env`、各类 API Key 均不纳入版本控制（见 `.gitignore`），复现请自备。

> **评审指引（先看这里）**：请直接使用 `main` 分支（`git clone` 后的默认 HEAD 就是最新代码），或 `git checkout v1.1-submit`（代码相同的评审快照）。
> **不要** checkout `v1.0-final`——它是 2026-10-31 的冻结快照，缺 `python-multipart`、PDF 中文字体、试样图落盘三项修复，会出现服务起不来或报告试样图显示占位。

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
| 单图诊断报告 | 已实现 | 按一条单图检测记录生成独立报告（图片信息、指标对比、异常项、AI 建议），不归入任何批次 |
| AI 智能问答 | 部分实现 | 独立页面；基于真实检测数据的工具型问答（工具查询 + 数字校验），依赖外部 LLM，无密钥时自动降级为关键词直查 |
| 回归测试台 | 已实现 | 10 例固定回归 + 结论词护栏，防 AI 改坏判定 |

## 3. 10 分钟快速复现

### 路线 A：完整模式（含 AI 问答/报告润色）

```bash
# 1. 拉代码
git clone https://github.com/kekyu/industrial_yolo_crimp_new.git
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
git clone https://github.com/kekyu/industrial_yolo_crimp_new.git
cd industrial_yolo_crimp
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd workbench\frontend && npm install && npm run build && cd ..\..
.venv\Scripts\python.exe -m uvicorn workbench.backend.app:app --port 8765
```

降级后的能力：检测/测量/判定/报告/回归全部可用；AI 问答仍可提问，但回答改为**本地工具直出数据**，顶部注明「模型的话没能通过校验：模型没有给出内容」；视觉二诊开关置灰，报告"成因建议"段落走本地模板。不会出现白屏或崩溃。

### Linux 额外一步：确认有中文字体（否则 PDF 报告中文变方块）

`report_pdf.py` 会按顺序去找系统中文字体（Windows 找微软雅黑，Linux 找文泉驿 / Noto CJK / AR PL UMing）。一个都找不到时就退回 `Helvetica`，PDF 里的中文全部渲染成方块。Ubuntu 桌面版一般自带 Noto CJK，先检查：

```bash
fc-list :lang=zh | head -3
```

有输出就不用装；最小化安装、Docker 镜像等场景通常没有，再补装一个：

```bash
sudo apt install -y fonts-wqy-zenhei   # 或 fonts-noto-cjk / fonts-wqy-microhei
```

装完字体要**重启后端服务**再生成报告：字体名在进程内只解析一次并缓存，之前已退回 `Helvetica` 的进程不会自己换回来；已生成的旧 PDF 也不会自动修复，需重新导出一次。

## 4. 环境与依赖

| 软件 | 要求版本 | 检查命令 | 我实测的版本 |
|---|---|---|---|
| Python | ≥ 3.11（3.14 实测） | `python --version` | 3.14.3 |
| Node.js | ≥ 20 | `node --version` | 24.12.0 |
| 浏览器 | Chrome / Edge 近期版本 | — | Edge |
| 中文字体 | Linux 需有（桌面版通常自带，容器里没有） | `fc-list :lang=zh` | 虚拟机自带 Noto CJK |

依赖清单：后端见 `requirements.txt`（已锁定），前端见 `workbench/frontend/package-lock.json`（已提交）。

## 5. 环境变量

模板见仓库根目录 `.env.example`，复制为 `workbench/backend/ai/local.env` 后填值。

| 变量名 | 是否必填 | 作用 | 不填会怎样 |
|---|---|---|---|
| `CRIMP_LLM_API_KEY` | 可选 | DeepSeek 语言模型（AI 问答、报告润色） | AI 问答退回本地工具直出数据（无模型解释），判定不受影响 |
| `CRIMP_QWEN_API_KEY` | 可选 | Qwen 视觉模型（规格书识别） | 规格书建档不可用 |
| `CRIMP_VLM_SECOND_OPINION` | 可选 | 外部视觉二诊服务端总开关，填 `1` 开启 | 二诊只能走本地规则，不联网发图 |

## 6. 复现实测记录

干净机器（未装过本项目）的完整记录在提交包 `03_复现指南/10分钟实测记录.md`，与本节命令一一对应。

本项目环境变量全部可选（不填自动降级），数据库首次启动自动创建，因此没有「配环境变量」「初始化数据」两个独立步骤。

实测环境：VMware 虚拟机，Ubuntu 22.04，Python 3.12.16，Node 20.20.2，Git 2.34.1。命令为 Linux 版，Windows 命令见第 3 节路线 A。

### 6.1 优化后实测（2026-12-22）

| 项 | 内容 |
|---|---|
| 机器 | VMware 虚拟机（Ubuntu 22.04.5，2 核 / 4 GB 内存 / 40 GB 磁盘） |
| 是否首次 | 全新虚拟机，未装过本项目 |
| 测试日期 | 2026-12-22 |
| 总耗时 | **2 分 34 秒**（第 2–5 步合计，不含启动与首次打开页面） |

| 步骤 | 命令 | 实测耗时 | 备注 |
|---|---|---|---|
| 2. 拉代码 | `git clone git@github.com:kekyu/industrial_yolo_crimp_new.git` | 117 秒 | 91.28 MiB，834 KiB/s；SSH 22 端口不通，走 `ssh.github.com:443` + 本机代理 |
| 3. 建虚拟环境 | `python3.12 -m venv .venv` | 1 秒 | — |
| 4. 装后端依赖 | `pip install --no-index --find-links ~/wheels -r requirements.txt` | 22 秒 | 62 个离线 wheel（418 MB），torch 为 `2.16.0+cpu`，不含任何 `nvidia-*` 包 |
| 5. 前端安装与构建 | `cd workbench/frontend && npm install --registry=https://registry.npmmirror.com && npm run build` | 5 秒 + 8 秒 | npm 走国内镜像；vite 构建 2198 个模块 |
| 6. 启动 / 7. 打开页面 | `python -m uvicorn workbench.backend.app:app --port 8765` | 未单独计时 | 启动日志 `Application startup complete.`，首屏 `SYSTEM ONLINE` 与 `YOLO SEG` 均为绿 |

> 与 2026-11-01 的首次记录相比，流程与命令未变，只改了依赖来源：离线 wheel 里预置 CPU 版 torch，不再下载约 600 MB 的 CUDA 包，第 4 步从 720 秒降到 22 秒。

### 6.2 优化前对照（2026-11-01，联网直装）

| 项 | 内容 |
|---|---|
| 测试日期 | 2026-11-01 |
| 总耗时 | 16 分 14 秒（第 2–5 步合计） |
| 耗时构成 | clone 62 秒、venv 54 秒、`pip install -r requirements.txt` 720 秒（其中约 600 秒是 `nvidia-cublas-cu12` 227 MB 与 `nvidia-cudnn-cu12` 365 MB）、前端 94 秒 + 44 秒 |

> 该次超过 10 分钟的原因已定位为 CUDA 依赖，优化后的实测数据见 6.1。

## 7. 验收清单（跑起来该看到什么）

- [ ] 服务启动，终端无报错 → 期望看到：`INFO:     Application startup complete.` 与 `INFO:     Uvicorn running on http://127.0.0.1:8765`。模型加载成功的 `模型就绪` 日志被 uvicorn 默认日志级别屏蔽、终端不打印，以首页顶栏 `YOLO SEG` 显示绿色「无异常」为准
- [ ] 打开首页 → 期望看到：CrimpVision 工作台，顶栏 `SYSTEM ONLINE` 为绿色；左侧四组共 9 项——检测工作台（单图检测／批量检测／历史记录／数据面板）、数据管理（规格书与限值）、质量护栏（检测追溯／固定回归）、AI 智能辅助（AI 智能问答／诊断报告）
- [ ] 单图检测 → 操作：上传一张压接切片图；期望：出轮廓叠图 + Ch/Cw/αw/La/Bt 数值 + 判定卡
- [ ] 降级场景 → 操作：不配任何密钥直接启动，进入「AI 智能辅助 → AI 智能问答」，选批次后问「这批一共有多少样本、多少项指标？」；期望：回答顶部为「**以下是工具直接查到的数据**（模型的话没能通过校验：模型没有给出内容）」，下方仍给出批次汇总与指标表，判定卡照常显示
- [ ] 数据留痕 → 期望：批量检测后在"历史记录"页看到批次记录；进入「AI 智能辅助 → 诊断报告」，选该批次生成报告，PDF 内中文正常显示、试样图片位置有缩略图（不是灰色「无图片」占位）

### 实测结论（2026-11-01，VMware 虚拟机 / Ubuntu 22.04）

冷启动后逐条走查，结果如下：

- 启动：终端出现 `Application startup complete.` 与 `Uvicorn running on http://127.0.0.1:8765`，无报错
- 首页：`SYSTEM ONLINE` 为绿色，`YOLO SEG` 显示绿色「无异常」，左侧四组 9 项导航齐全
- 单图检测：上传一张压接切片图后出轮廓叠图，Ch/Cw/αw/La/Bt 五项数值与判定卡正常显示
- 降级场景：不配密钥时「AI 智能问答」返回工具直出数据，顶部注明「模型的话没能通过校验：模型没有给出内容」，判定卡与数值不受影响
- PDF 报告：在「诊断报告」页选批次生成并导出成功，中文全部正常显示，试样图片位置显示真实缩略图
- 数据留痕：历史页可见批次记录（实测批次创建于 2026-11-01 15:09）

> 若 PDF 里试样图片位置显示灰色「无图片」，说明该批次是在"保存原图"逻辑上线前入库的，磁盘上没有原图可放（见第 11 节已知限制）。重新做一次单图检测并保存到新批次即可。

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

**Q：PDF 报告里中文全是方块 / 口口口**
- 原因：Linux 上系统没有中文字体（或字体只有 Windows 路径），`report_pdf.py` 退回了只含拉丁字符的 `Helvetica`
- 解决：先 `fc-list :lang=zh` 检查，为空则 `sudo apt install -y fonts-noto-cjk`（或 `fonts-wqy-zenhei`），然后重启后端、重新导出（旧 PDF 不会自动修复）

**Q：PDF 报告在弹窗里空白**
- 原因：早期版本 `FileResponse` 默认 `attachment` 会让浏览器下载而非内嵌渲染（已修复为 `inline`）
- 解决：更新到最新提交；若仍空白，点"下载 PDF"用本地阅读器打开核对

## 9. AI 协同说明

| 项 | 内容 |
|---|---|
| 使用的工具 | Trae（Claude / Kimi 模型）、DeepSeek、Qwen |
| 怎么用的 | 任务由人拆解，AI 生成初版代码，人审查后逐处修改；判定逻辑（限值应用、漂移口径）一律由规则引擎直出，AI 只做解释 |
| 对话记录 | 整理后的快照见提交包 `02_AI对话快照/`（6 个案例，均已按模板脱敏归档） |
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

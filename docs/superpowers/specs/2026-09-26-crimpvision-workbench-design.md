# CrimpVision 质检工作台(A1+A5)设计文档

日期:2026-09-26
状态:已与用户确认,待实施
施工方案出处:`build_competition_prd.py` 第十一部分「施工颗粒度」A 线 A1/A5
(底线 A1–A5 + B1,M2 里程碑「全流程可演示」截止 2026-09-27)

## 一、目标

做一个本地运行的质检工作台网页:上传一张压接截面原图 → 一键自动检测(本地 ONNX 推理)+ 测量 → 图上画出内外轮廓与测量线 → 右侧面板显示 Ch/Cw/αw(+La)数值与状态 → 可导出 CSV。

范围仅为 **A1(上传图片并显示)+ A5(数据面板 + 导出 CSV)**,同时串起已完成的 A2 检测与 A3 测量后端,形成一条龙全流程(用户已确认)。

## 二、技术选型(用户已确认)

| 决策 | 选择 | 理由 |
|---|---|---|
| 前端 | Vue 3 + Vite + Element Plus(UI 组件库,少量自定义样式) | 用户只会 Vue,页面可自行维护;Upload/Descriptions/Loading 等现成组件,演示观感专业 |
| 后端 | FastAPI + uvicorn(纯 Python 薄封装) | 复用现有 Python 推理/测量代码;构建后的前端 dist 由 FastAPI 托管,单进程 |
| 推理 | ultralytics `YOLO(models/best.onnx)`,模型常驻内存 | 本地 .venv 已有 ultralytics 8.4.160 + onnxruntime;onnx 权重自动走 ONNX Runtime CPU 后端;常驻省掉每次 3~4s 加载 |
| 演示形态 | 浏览器页面(现在),后期可 pywebview 套壳成 app | 用户已确认「现在做网页看效果 后期做 app」;前端只经 HTTP API 与后端通信,套壳时零改动 |
| 新依赖 | fastapi、uvicorn、python-multipart(multipart 上传必需) | 全部纯 Python,`pip install` 即可;不引入其他第三方包 |

环境事实:.venv 已有 ultralytics 8.4.160、torch 2.14(CPU)、onnxruntime 1.30、opencv、numpy、Pillow;Node v24.12 + npm 已装;`models/best.onnx` 已存在。

## 三、架构与目录

```
workbench/                        # 新增目录,不改动现有根目录脚本
  backend/
    engine.py                     # 单图管线: 推理 → measure_all → 画线 → PNG bytes
    app.py                        # FastAPI: lifespan 加载模型 + 托管 frontend/dist + API 路由
    tests/
      test_api.py                 # API 错误路径自动测试(不加载模型)
  frontend/                       # Vue 3 + Vite 单页
    src/App.vue                   # 唯一页面组件
    ...
  run_workbench.bat               # 双击: 用 .venv 起 uvicorn + 自动开浏览器
```

依赖关系与复用:

- `engine.py` 调 `crimp_measure/measure_full.py` 的 `measure_all(outer, inner)` 算 Ch/Cw/αw/La;
- 画图复用 `measure_run.py` 的 `draw_one()`(写临时 PNG 再读回 base64,不复制画图代码);
- 预测直接用 ultralytics 对单张图推理:`model.predict(source=<临时图片文件>, conf=0.5, imgsz=<可选>)`,REFINE=False(CPU 慢,工作台不需要两段式);
- 不 import `_ssh_predict.py`(那是批处理桥,与工作台无关)。

## 四、后端 API 契约

### 4.1 `GET /api/health`

返回模型就绪状态。模型未加载时 HTTP 503 + `{"status": "model_not_ready"}`;就绪时 `{"status": "ok"}`。

### 4.2 `POST /api/analyze`(一条龙核心接口)

入参:multipart 表单,字段名 `file`,值为原图(jpg/jpeg/png/bmp)。

响应(HTTP 200,`status` 字段表达领域级结果):

```json
{
  "status": "ok",
  "sample": "3.11 913508公1 2#.jpg",
  "image": "data:image/png;base64,....",
  "time_cost": {"detect_s": 8.3, "measure_s": 0.4},
  "measures": [
    {"name": "Ch",  "value": 213.45, "unit": "px",  "line": [[x1, y1], [x2, y2]], "pass": null},
    {"name": "Cw",  "value": 340.12, "unit": "px",  "line": [[x1, y1], [x2, y2]], "pass": null},
    {"name": "αw",  "value": 12.3,   "unit": "deg", "line": [[x1, y1], [x2, y2]], "pass": null},
    {"name": "La",  "value": 180.21, "unit": "px",  "line": [[x1, y1], [x2, y2]], "pass": null}
  ]
}
```

- `image`:结果 PNG(原图 + 外/内轮廓 + 最小外接矩形 + Cw/Ch/αw 测量线 + 左上角数值文字),base64 内嵌,前端 `<img src>` 直接显示;
- `measures[i].value` 可为 `null`(如未检出铜股线时 αw/La 为 null);`pass` 像素优先阶段恒为 `null`;
- 未检出任何轮廓:`status = "no_detection"`,`image` 为原图(无叠加),`measures` 为空数组;
- 只有外轮廓、无内轮廓:`status = "partial"`,Ch/Cw 有值,αw/La 为 null;
- 几何计算失败:`status = "geometry_error"` + `error` 字段写明原因(复用 GeometryError.status)。

HTTP 错误码:

| 码 | 情形 |
|---|---|
| 400 | 文件不是图片 / 图片解码失败 |
| 413 | 文件过大(上限 20 MB) |
| 503 | 模型未就绪(启动尚未完成或权重缺失) |
| 500 | 未预期异常(返回 `{"detail": ...}`,不泄露堆栈) |

### 4.3 CSV 导出

**前端实现**,不发后端请求:JS 拼 CSV,列与 `measure_run.py` 的 `FIELDS` 一致
(`sample,ch_px,cw_px,aw_deg,la_px,status`),UTF-8 带 BOM,浏览器 Blob 下载,文件名 `<样本名>_measure.csv`。

## 五、engine.py 单图管线

```
analyze_file(file_bytes, filename, imgsz) -> (status, sample, image_b64, measures, time_cost)
  1. 原图 bytes 写临时目录 <temp>/<uuid>/<filename>(中文文件名安全, 推理后整目录删除)
  2. model.predict(source=临时文件, conf=0.5, imgsz=imgsz)[0]
       → objs: [{poly, cls, conf}]  (cls 0=copper strands, 1=crimp border)
  3. 同类多检框取面积最大者; outer=crimp border 多边形, inner=copper strands 多边形(可缺)
  4. 无 outer → status=no_detection, 返回原图 bytes 的 base64
  5. measures = measure_all(outer, inner)  (outer 必在; inner 缺时 Ch/Cw 照算, αw/La=None)
  6. 画图: 调 measure_run.draw_one(stem, outer, inner, 临时原图路径, 临时 png 路径, canvas_size)
       → 读回 PNG → base64
  7. 返回 status(ok / partial / geometry_error)
```

- 模型:`app.py` lifespan 中 `YOLO(models/best.onnx)` 加载一次,存 `app.state.model`;加载失败(权重缺失)时进程照常起,`/api/health` 报 503、`/api/analyze` 报 503;
- imgsz:请求参数或前端高级选项,**默认 640(CPU 约 3~5s)**,可选 1024(约 8~12s,轮廓更细),对应性能预算演示开关;
- 置信度固定 0.5(与 `_ssh_predict.py` 的 CONF 一致,实测 0.25 出假框);
- 临时文件用完即删,不落盘到项目目录。

## 六、前端(Vue 3 单页)

依赖:`element-plus`(npm),全量引入(单页应用,包体积无所谓)。

布局(Element Plus 组件 + 少量自定义样式,深色主题):

```
┌─────────────────────────────┬────────────────────────┐
│  上传区(拖拽/点击)          │  样本号  xxx.jpg       │
│                             │  Ch     213.45 px      │
│  [结果图: 轮廓+测量线]      │  Cw     340.12 px      │
│                             │  αw     12.30 deg      │
│  (检测中转圈 + 耗时提示)    │  La     180.21 px      │
│                             │  status  ok            │
│                             │  [导出 CSV]            │
└─────────────────────────────┴────────────────────────┘
```

组件映射:

| 界面元素 | Element Plus 组件 |
|---|---|
| 上传区(拖拽/点击) | `el-upload`(drag 模式,`auto-upload` 关闭,自己 fetch `/api/analyze`) |
| 结果图 | `el-image` + `v-loading` 遮罩 |
| 右侧数据面板 | `el-descriptions`(样本号、Ch/Cw/αw/La、status、耗时) |
| 错误提示 | `el-alert`(常驻)或 `ElMessage`(短暂) |
| imgsz 高级选项 | `el-radio-group` |
| 导出按钮 | `el-button`(done 状态可用) |

状态机:

| 状态 | 界面 |
|---|---|
| idle | 上传区;已有结果时显示上次结果 |
| analyzing | 上传区变灰、图上转圈、提示「检测中(约 10 秒)…」 |
| done | 结果图 + 面板 + 导出按钮 |
| error | 红色提示条 + 重试 |

- 导出 CSV 仅 done 状态可用;数值 null 显示为 `N/A`,CSV 中留空;
- 高级选项一行(默认收起):imgsz 640(快)/ 1024(细);
- 前端请求超时 120s,超时报「检测超时,请重试」。

## 七、错误处理

| 情形 | 行为 |
|---|---|
| 上传非图片 | 后端 400,前端红条「请上传 jpg/png/bmp 图片」 |
| 文件 >20MB | 后端 413,前端提示压缩后重试 |
| 未检出轮廓 | status=no_detection,面板显示「未检出端子轮廓,可尝试 imgsz 1024」 |
| 只有外轮廓 | status=partial,αw/La 显示 N/A |
| 几何失败 | status=geometry_error,面板显示失败原因(status 原文) |
| 模型权重缺失 | 启动日志报错路径 + /api/health 503 + 前端红条「模型未就绪:models/best.onnx 不存在」 |
| 后端未启动 | 前端 fetch 失败 → 「后端未启动,请双击 run_workbench.bat」 |

## 八、测试策略

| 层 | 方式 |
|---|---|
| engine 单图管线 | 手动冒烟:`new_images/` 取 1 张真实图,断言四参数合理(Ch<Cw、αw∈[0,30]) |
| API 错误路径 | pytest + httpx TestClient(**不触发 lifespan**,模型保持 None):非图片 400、超大 413、模型未就绪 503 |
| 全链路 /api/analyze | 手动验证(单图 3~12s 视 imgsz,不进自动化) |
| 前端 | 手动跑通(功能优先,UI 后续;组件测试留到 A6 时再说) |
| measure_all | 已有 crimp_measure/supporting_angle 测试守护,不改动 |

## 九、启动与演示

`run_workbench.bat`:

1. 检查 `models/best.onnx` 存在,缺失则弹提示并列出 `_ssh_export_onnx.py` 用法;
2. `C:\IndustrialYOLO\.venv\Scripts\python.exe -m uvicorn workbench.backend.app:app --port 8765`(从项目根目录启动,workbench 是包);
3. 等待 `/api/health` 就绪后自动打开浏览器 `http://localhost:8765`。

演示全程本地、断网可用,不依赖 AutoDL 远程。

## 十、明确不做(本期)

- A6 拖点编辑联动(contour_editor 原型仍在,下期接)
- B 线全部(B1 聊天框、B2 报告、B3 建档、B4 二诊、B5 降级录像)
- 规格判定:`pass` 字段恒 null,公差规则库后续接入
- mm 换算:无标定信息,面板只显示 px/deg(unit 由后端返回,前端原样显示,为后续 mm 留口)
- 批量处理、历史记录、用户登录
- 前端单测(功能优先,UI 细节后续调)

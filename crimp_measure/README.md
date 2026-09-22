# 压接端子 CH/CWM 批处理工具

从压接截面标注计算压接高度 CH 和可测量压接宽度 CWM。

## 口径

取 `crimp border` 轮廓凸包的**最小面积外接矩形**：长边 = CWM，短边 = CH。
该口径对样品摆放角度不敏感，适合批量处理。

这里的 **CWM 是可测量压接宽度**（Measurable Crimp Width），量的是导体压接处**最外边缘**之间的距离。
它和标准里的 **CW 压接宽度**不是同一个量——CW 量的是左右两个**卷曲半径圆**切点之间的距离，
而卷曲半径是压接钳口的参数（标准原文称之为 tool-dependent），从标注掩膜上无法稳定提取。
详见 `docs/design.md` 第三节。

## 安装

需要 Python 3.9 或更高（`numpy>=2.0` 的下限）。

    pip install -r requirements.txt

## 用法

    python measure.py                              # 跑默认目录（config.py 里配置）
    python measure.py --fmt yolo                   # 改用 YOLO txt 输入
    python measure.py --scale 0.0042               # 额外输出毫米列
    python measure.py --no-overlay                 # 只出 CSV，不画核对图
    python measure.py --input D:\other\labelme --out D:\other\out

    python sheet.py                                # 拼一张全批总览图（需先跑 measure.py）

## 输出

    out/result.csv              每行一个样本，utf-8-sig 编码，Excel 可直接打开
    out/overlay/<样本名>.png     核对图，叠加外接矩形和 CH/CWM 测量线
    out/sheet.png               全批总览图，11 列 × N 行，每格带 #NN / CH / CWM / 倾角
    out/sheet_index.txt         序号到样本名的对照表，配合总览图上的 #NN 使用

## CSV 列

| 列 | 含义 |
|---|---|
| sample | 样本名 |
| cwm_px / ch_px | 可测量压接宽度 / 压接高度（像素） |
| cwm_mm / ch_mm | 毫米值，未提供 `--scale` 时留空 |
| angle_deg | 外接矩形长边倾角 |
| fill_ratio | 矩形面积 ÷ 凸包面积，恒 ≥ 1；同批内明显偏离的样本值得回看 |
| n_points | 轮廓顶点数 |
| status | ok / no_overlay_image / overlay_write_failed / missing_crimp_border / too_few_points / degenerate_hull / missing_image_size |

`cwm_px` / `ch_px` 是矩形边长。矩形长边方向就是工具认定的**基准线方向**，核对图上两条测量线各按标准画：

- **CWM 线平行于长边**，画在轮廓最宽处，两端都落在轮廓上。
- **CH 线垂直于长边**，从轮廓最高点投影下来，起点在轮廓上、终点落在长边上（CH 本来就是到基准线的距离，不是轮廓上两点之间的距离）。

CWM 线是矩形内部的平行弦，比报出的长边**短**一点（实测中位 -0.13%、最大 -0.97%）；
CH 线走满整个跨度，线长**正好等于** `ch_px`。数值按标准沿基准线方向量，仍取矩形边长，这个差异是有意的。

## 换数据要改什么

数据目录的查找顺序写在 `config.py` 开头：**项目内存在 `data\` 文件夹就用它**，没有才回退到
`config.py` 里写死的绝对路径。所以拿到这个包的人把数据放在 `data\` 下就能直接跑，不用改任何东西；
换数据就是替换 `data\` 里的内容，或改 `config.py` 里的 `DATA_DIR`。

`data\` 下要有三个子目录：`labelme\`（.json）、`labels\`（.txt）、`pred_vis\`（底图）。

新批次的图像尺寸与旧批不同时，务必同步更新 `config.py` 里的 `DEFAULT_IMAGE_SIZE`，
否则 YOLO txt 输入的像素换算会错。

## 测试

    python -m pytest -v

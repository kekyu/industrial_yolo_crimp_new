# -*- coding: utf-8 -*-
"""
geometry_utils.py — 支撑角（Supporting Angle, αw）核心几何算法（CLAUDE.md §3 凸包缺陷法）

数据流（第 0~3 步）：
    外轮廓 crimp_border ──→ 第0步 水平摆正 ──→ 第1步 垂直中心线（黄色中垂线）─┐
    内轮廓 copper_strands ─┘                                                ├─→ 第3步 夹角 αw
    内轮廓（摆正后）──→ 第2步 凸包缺陷定位 P3（铜芯尖端）──────────────────┤
    外轮廓（摆正后）──→ 第2步 凸包缺陷定位 P4（外层凹陷最低点）──────────────┘

    关键点定义（2026-09 用户人工看图后确认，两次修正）：
        P3 = 铜芯尖端 = 内轮廓顶部两个 V 槽之间的最高处（凸起峰），
             不是 V 槽最深处（第一版定位，已废弃）
        P4 = 外层凹陷最低点 = P3 上方的外轮廓的最凹陷处（第三版定义，2026-09-22 确认）：
             在外轮廓顶边缺陷段内、y < P3.y 的点中，取距凸包弦最深的局部谷底。
             旧版取凹腔 far 点，凹腔深时 far 点低于 P3（实测达轮廓高度 75%+），已废弃

    第3步支撑角定义（P3P4 连线法）：
        αw = 直线 P3→P4 与垂直中心线（黄色中垂线，方向 (0,-1)）的无符号锐夹角，
            即 atan2(|Δx|, |Δy|)，范围 [0°, 90°]。
        物理含义：铜芯 V 槽底 → 外壳凹腔底的连线，压接越正越接近竖直，αw 越接近 0°。
        旧定义（两槽壁斜线 P1→P3、P2→P3 与垂直方向夹角平均）已废弃。

坐标约定（全文统一）：
    - OpenCV 图像坐标系：x 向右、y 向下
    - 角度"视觉倾角 ψ"：长轴与水平线夹角，右端翘起为正（视觉逆时针为正），单位：度
    - 禁止使用最小二乘法拟合直线（CLAUDE.md 硬性约束），本模块全程只做刚体旋转与凸包几何
"""

import warnings

import cv2
import numpy as np

# ---------------- 阈值常量（CLAUDE.md §4 异常与边界处理规则） ----------------
MIN_DEFECT_DEPTH_PX = 2.0     # 缺陷"最远点距离"下限：小于此值视为毛刺或不存在 V 型槽（像素）
DEFECT_DEPTH_RATIO = 0.02     # 缺陷深度下限（内轮廓短轴的相对比例），与像素下限取较大者
MAX_TILT_DEG = 45.0           # 倾斜角超过此值触发"倾斜过大"警告
HEIGHT_DIFF_TOL_PX = 3.0      # 摆正验证：左右高度差容差下限（像素）
HEIGHT_DIFF_TOL_RATIO = 0.02  # 摆正验证：左右高度差容差（外轮廓高度的相对比例），与像素下限取较大者


# ==============================================================================
# 通用几何工具
# ==============================================================================
def ensure_ccw(points: np.ndarray) -> np.ndarray:
    """
    将点集统一为逆时针方向（CLAUDE.md §4：防止 P1/P2 顺序颠倒）。

    cv2.contourArea 对逆时针轮廓返回正值，顺时针返回负值，据此判断并反转。
    同时去除首尾重复的闭合点（Labelme 多边形常见）。
    """
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) >= 2 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    if len(points) < 3:
        raise ValueError(f"轮廓点数不足 3，无法构成多边形: {len(points)}")
    if cv2.contourArea(points) < 0:
        points = points[::-1].copy()
    return points


def _bbox_size(points: np.ndarray) -> tuple[float, float]:
    """点集外接矩形宽高 (w, h)。"""
    return float(points[:, 0].max() - points[:, 0].min()), float(
        points[:, 1].max() - points[:, 1].min()
    )


# ==============================================================================
# 第 0 步：水平摆正（倾斜校正）
# ==============================================================================
def _tilt_angle_deg(points: np.ndarray) -> tuple[float, dict]:
    """
    用 cv2.minAreaRect 求外轮廓的视觉倾角 ψ（长轴与水平线夹角，右端翘起为正）。

    为什么不用 minAreaRect 返回的 (w, h, a) 三元组直接算（重要，防越转越歪）：
      - OpenCV 版本间 (w, h, a) 的语义发生过变化：
        旧版（≤4.5）：w 可为长边或短边，水平横条返回 a ≈ 0；
        新版（5.x）：w 恒为短边，水平横条返回 a = -90。
        若按单一版本的约定写 w/h 分支公式，换版本后 ψ 会整体差 90°（实测踩坑）。
      - 版本无关的稳健做法：用 cv2.boxPoints 取矩形 4 个顶点（顺序约定各版本一致：
        v0→v1 为 w 边，v1→v2 为 h 边），取较长边作为长轴，用 atan2 直接求方向。

    倾角换算（图像坐标 y 向下）：
      - 长轴方向向量 v = (dx, dy)。右端翘起（视觉逆时针）时 dy < 0，
        故视觉倾角 ψ = -atan2(dy, dx)（单位换算为度），值域 (-180°, 180°]。
      - 长轴与反向 -v 同义，将 ψ 归一化到 (-90°, 90]：|ψ| > 90 时加减 180°。
        例：竖条（长轴竖直）ψ = ±90 → 归一化后仍是 ±90，摆正时旋转 ∓90° 将其放平。
    """
    rect = cv2.minAreaRect(points.astype(np.float32))
    box = cv2.boxPoints(rect)  # (4,2) 矩形顶点，顺序约定各版本一致
    edge_w = box[1] - box[0]   # w 边
    edge_h = box[2] - box[1]   # h 边
    long_edge = edge_w if np.linalg.norm(edge_w) >= np.linalg.norm(edge_h) else edge_h
    psi = -float(np.degrees(np.arctan2(long_edge[1], long_edge[0])))
    if psi > 90.0:
        psi -= 180.0
    elif psi <= -90.0:
        psi += 180.0
    return psi, {"rect": rect}


def _rotate_about(points: np.ndarray, center: np.ndarray, psi_deg: float) -> np.ndarray:
    """
    将点集绕 center 旋转 -ψ（即把倾角 ψ 摆正为 0）。

    旋转方向正负推导（防越转越歪）：
      - 视觉旋转 δ 度（右端翘起为正）的基向量作用：
          x 轴 (1,0) → (cosδ, -sinδ)   （y 向下，视觉逆时针 = 尖端上移 = y 减小）
          y 轴 (0,1) → (sinδ,  cosδ)
        故视觉旋转矩阵 R_vis(δ) = [[cosδ, sinδ], [-sinδ, cosδ]]
      - 端子当前倾角为 ψ，摆正需旋转 δ = -ψ，代入得校正矩阵：
          M = R_vis(-ψ) = [[ cosψ, -sinψ ], [ sinψ, cosψ ]]
        该矩阵恰为 cv2.getRotationMatrix2D(center, -ψ, 1.0) 的线性部分，
        与 OpenCV 文档"正角度 = 视觉逆时针"约定一致，可交叉验证。
      - 例：ψ = -10°（右端下垂 10°）→ M = R_vis(+10°) → 右端点被抬升 → 摆正 ✓
    """
    rad = np.deg2rad(psi_deg)
    M = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]], dtype=np.float64)
    return (points - center) @ M.T + center


def _height_diff_left_right(points: np.ndarray, cx: float) -> float:
    """
    摆正验证（CLAUDE.md 第0步第3条）：左右两半轮廓的底部高度差。

    左右划分：以摆正后点集 X 相对旋转中心 cx 划分。
    底部高度：每半取 y 最大者（图像坐标 y 向下，"最低点"即 y 最大）。
    """
    left = points[points[:, 0] < cx]
    right = points[points[:, 0] >= cx]
    if len(left) == 0 or len(right) == 0:
        return float("inf")
    return abs(float(left[:, 1].max()) - float(right[:, 1].max()))


# ==============================================================================
# 第 1 步：垂直中心线
# ==============================================================================
def _centerline_x(points: np.ndarray) -> float:
    """
    基于摆正后的外轮廓建立垂直中心线（CLAUDE.md 第1步）：
    取最左 / 最右 X 边界，均值为中心线 X 坐标。
    中心线方向向量 u = (0, -1)（竖直向上），与 X 坐标无关，此函数仅返回 cx 供诊断。
    """
    return float(points[:, 0].min() + points[:, 0].max()) / 2.0


# ==============================================================================
# 第 2 步：凸包缺陷法定位关键点 P3（铜芯尖端）/ P4（外层凹陷最低点）
# ==============================================================================
def _find_top_notch(
    contour_pts: np.ndarray,
) -> tuple[int, int, int, float] | None:
    """
    在轮廓上定位"开口朝上"的最深凸包缺陷，返回 (s_idx, e_idx, far_idx, depth_px)
    —— 均为轮廓点索引（摆正后点集的索引），坐标由调用方自行取值。

    s/e = 缺陷起点/终点（凹陷两肩，凸包顶点）；far = 缺陷最远点（凹陷最深点）。
    本函数对内外轮廓通用（同一"顶部凹陷"几何判据）：
      - 内轮廓 copper_strands：两肩之间含顶部凹入区（两个 V 槽 + 中间凸起），
        far = 较深的那个 V 槽底；铜芯尖端 P3 需用 _find_ridge_between_notches
        在两肩之间的轮廓段内进一步定位（两 V 槽之间的最高处）
      - 外轮廓 crimp_border：far = 最深凹腔底；P4 不直接取 far，需用
        _find_p4_above_p3 在缺陷段内进一步定位（P3 上方的最凹陷处，见其 docstring）

    CLAUDE.md 第2步逻辑：
      1. 点集转 np.int32（convexityDefects 输入要求），计算凸包（索引形式）
      2. cv2.convexityDefects 计算缺陷，每行 [start_idx, end_idx, far_idx, fixpt_depth]
         - start_idx / end_idx：凸包上相邻顶点的轮廓索引（缺陷两侧的"肩"）
         - far_idx：缺陷内离凸包边最远的轮廓点（凹陷最深点）
         - fixpt_depth：定点格式距离，**需除以 256 才是真实像素距离**（API 陷阱）
      3. 筛选（毛刺干扰过滤 + 顶部约束）：
         a. depth > max(MIN_DEFECT_DEPTH_PX, 短轴 × DEFECT_DEPTH_RATIO) 过滤伪缺陷
         b. 缺陷必须"开口朝上"：start/end 两肩的 Y 均小于 far 点 Y（只认顶部凹陷；
            真实凹陷深度可达轮廓高度 50%+（实测外轮廓 174~340px），
            far 会低于质心，故不用"far 在质心之上"判据）
      4. 在通过筛选的缺陷中取深度最大者

    返回 None 的情形（调用方需据此抛警告，CLAUDE.md §4）：
      - 轮廓完全凸（无任何缺陷）
      - 最大缺陷深度 < 阈值（判定"无 V 型槽 / 压接不良"）
      - 不存在"开口朝上"的深缺陷（凹陷在底部或数据异常，疑似图像上下颠倒）
    """
    # 注意：必须 np.rint 四舍五入而非直接 astype（astype 是截断）。
    # 摆正旋转会引入 ±1e-5 量级浮点误差，截断会让 325.99998 → 325，
    # 微小偏差可改变凸包顶点判定（OpenCV 整数凸包算法对近共线顶点敏感，实测踩坑）。
    contour = np.rint(contour_pts).astype(np.int32)
    hull = cv2.convexHull(contour, returnPoints=False)  # 索引形式，供 convexityDefects 使用
    if hull is None or len(hull) < 3:
        return None

    defects = cv2.convexityDefects(contour, hull)
    if defects is None or len(defects) == 0:
        return None  # 完全凸，无凹陷
    # OpenCV 版本差异：旧版返回 (N,1,4)，新版（5.x）返回 (N,4)，统一 reshape 兼容
    defects = defects.reshape(-1, 4)

    # 深度阈值：像素下限与相对下限（短轴比例）取较大者，过滤毛刺产生的伪缺陷
    _, short_axis = _bbox_size(contour_pts)
    depth_threshold = max(MIN_DEFECT_DEPTH_PX, short_axis * DEFECT_DEPTH_RATIO)

    best: tuple | None = None
    best_depth = -1.0
    for d in defects:
        s, e, f, fixpt = (int(d[0]), int(d[1]), int(d[2]), float(d[3]))
        depth = fixpt / 256.0
        if depth <= depth_threshold:
            continue  # 毛刺干扰：最远点距离过小的缺陷忽略
        # 顶部约束：缺陷必须"开口朝上"——两肩（start/end）位于 far 点之上（y 更小）。
        # 不用"far 点在质心之上"判据的原因（真实数据实测踩坑）：
        #   真实凹陷深度可达轮廓高度的 75%+（外轮廓 Ω 形凹腔实测 174~340px），
        #   凹陷底天然低于质心，会被旧判据误杀；而"开口朝上"直接刻画
        #   "顶部凹陷"的几何本质，且天然排除底部缺陷（图像上下颠倒的情况）。
        if contour[s][1] >= contour[f][1] or contour[e][1] >= contour[f][1]:
            continue
        if depth > best_depth:
            best_depth = depth
            best = (s, e, f)

    if best is None:
        return None
    return best[0], best[1], best[2], best_depth


def _find_ridge_between_notches(
    contour_pts: np.ndarray, s_idx: int, e_idx: int
) -> np.ndarray | None:
    """
    在两肩之间的轮廓段内定位"两个 V 槽之间的最高处"（铜芯尖端 P3）。

    输入：摆正后轮廓点集 + 顶部缺陷的两肩索引（_find_top_notch 的 s/e）。
    段 = 轮廓上从 s_idx 沿轮廓顺序走到 e_idx 的点列（含两端肩点）。

    几何原理（真实数据实测）：
      铜芯顶部凹入区由两个 V 槽构成，两槽之间夹一个凸起峰：
        肩1 ──→ 槽1底 ──→ 凸起峰 P3 ──→ 槽2底 ──→ 肩2
      峰 = 两个最深局部谷之间的 y 最小点。

    毛刺防护（真实数据踩坑：far 槽底常由多个相邻点构成，
    局部谷检测会把槽底相邻点误判为两个谷）：
      1. 段内检测局部谷（y 局部最大 = 凹槽底）
      2. 谷合并：相邻两谷之间若无"显著峰"（峰距弦深度 ≥ 0.8 × 较浅谷深度），
         视为同一 V 槽的槽底毛刺，合并（保留更深者）
      3. 合并后取两个最深谷，P3 = 两谷之间的 y 最小点
      4. 峰显著性验证：P3 距弦深度必须 < 0.8 × 较浅谷深度，否则判定
         "无中间凸起"（单 V 槽或结构异常），返回 None

    返回：P3 坐标（Nx2 float64，摆正坐标系）；单 V 槽或无显著凸起时返回 None。
    """
    contour = np.rint(np.asarray(contour_pts)).astype(np.int32)
    n = len(contour)
    # 构造两肩之间的轮廓段索引（沿轮廓顺序：s → e，跨越数组尾时回绕）
    if s_idx > e_idx:
        seg_idx = list(range(s_idx, n)) + list(range(0, e_idx + 1))
    else:
        seg_idx = list(range(s_idx, e_idx + 1))
    seg = contour[seg_idx]
    ys = seg[:, 1]

    # 距凸包弦（两肩连线）的深度：点 P 到弦 AB 的垂直距离
    a = contour[s_idx].astype(np.float64)
    b = contour[e_idx].astype(np.float64)
    ab = b - a
    ap = seg.astype(np.float64) - a
    t = np.clip(ap @ ab / np.dot(ab, ab), 0.0, 1.0)
    depth = np.linalg.norm(ap - np.outer(t, ab), axis=1)

    # 1. 段内局部谷（y 局部最大 = 凹槽底，平台取中间点）
    valleys = []
    for i in range(1, len(seg) - 1):
        if ys[i] >= ys[i - 1] and ys[i] >= ys[i + 1]:
            valleys.append(i)

    # 2. 谷合并：同一 V 槽的槽底毛刺并入最深谷，只保留"被显著峰隔开"的独立槽
    merged = valleys[:]
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for k in range(len(merged) - 1):
            i1, i2 = merged[k], merged[k + 1]
            if i2 - i1 <= 1:
                # 相邻索引必属同一槽底平台（真实数据踩坑：不合并会让槽底
                # 双点占据"两个最深谷"名额，把真正的第二槽挤掉）
                keep = i1 if depth[i1] >= depth[i2] else i2
                merged.pop(k + 1 if keep == i1 else k)
                changed = True
                break
            sub = seg[i1 : i2 + 1]
            ridge_depth = float(depth[i1 : i2 + 1].min())   # 两谷之间的最高点深度
            shallower = min(float(depth[i1]), float(depth[i2]))
            if ridge_depth >= 0.8 * shallower:
                # 无显著峰：视为同一 V 槽的起伏，合并（保留更深的谷）
                keep = i1 if depth[i1] >= depth[i2] else i2
                merged.pop(k + 1 if keep == i1 else k)
                changed = True
                break

    # 3. 取两个最深谷，P3 = 两谷之间 y 最小点
    if len(merged) < 2:
        return None  # 单 V 槽：无"两槽之间"可言
    deepest = sorted(merged, key=lambda i: depth[i], reverse=True)[:2]
    i1, i2 = sorted(deepest)
    sub = seg[i1 : i2 + 1]
    j = i1 + int(np.argmin(sub[:, 1]))
    p3 = seg[j].astype(np.float64)

    # 4. 峰显著性验证：P3 必须明显高于两个槽底，否则是毛刺而非凸起
    shallower = min(float(depth[i1]), float(depth[i2]))
    if float(depth[j]) >= 0.8 * shallower:
        return None  # 峰与谷深接近：无中间凸起（单 V 槽或异常结构）
    return p3


def _find_p4_above_p3(outer_aligned: np.ndarray, p3: np.ndarray) -> np.ndarray | None:
    """
    定位 P4 = P3 上方的外轮廓的最凹陷处（第三版定义，2026-09-22 用户确认）。

    与旧版（P4 = 外轮廓最深凹腔的 far 点）的区别（真实数据实测踩坑）：
      旧版直接取凸包缺陷 far 点，凹腔深时 far 点会低于 P3（Ω 凹腔深达
      轮廓高度 75%+，far 落在外壳下半部），不符合"P4 在 P3 上方"的物理位置。
      新版把搜索范围限制在外轮廓顶边缺陷段内 y < P3.y 的点：

      1. _find_top_notch 取"开口朝上"最深缺陷，得两肩与缺陷段
      2. 段内筛选 y < P3.y 的点（P3 上方的顶边部分）
      3. 局部谷检测（y 局部最大 = 凹痕底；相邻索引同属一个凹痕平台，合并为一组）
      4. 取距凸包弦最深的谷底作为 P4
      5. 范围内无显著凹痕（最深深 < MIN_DEFECT_DEPTH_PX）时，
         退化为该范围最深处并警告（凹腔整体在 P3 下方的数据会触发，需人工核对）

    返回：P4 坐标（Nx2 float64，摆正坐标系）；外轮廓无合格缺陷或
    P3 上方无任何缺陷段内点时返回 None。
    """
    outer_defect = _find_top_notch(outer_aligned)
    if outer_defect is None:
        return None
    s, e, _f, _d = outer_defect
    contour = np.rint(outer_aligned).astype(np.int32)
    n = len(contour)
    # 两肩之间的缺陷段（沿轮廓顺序，跨越数组尾时回绕）
    if s > e:
        seg = np.concatenate([contour[s:], contour[: e + 1]])
    else:
        seg = contour[s : e + 1]
    # P3 上方（图像坐标 y 向下，"上方"= y 更小）的段内点
    above = seg[seg[:, 1] < p3[1]]
    if len(above) == 0:
        return None
    ys = above[:, 1].astype(np.float64)
    chord_y = float(contour[s][1])
    # 局部谷 = y 局部最大（凹痕底）；相邻索引同属一个凹痕平台，合并为一组
    valleys = [i for i in range(1, len(ys) - 1) if ys[i] >= ys[i - 1] and ys[i] >= ys[i + 1]]
    groups = []
    for i in valleys:
        if groups and i - groups[-1][-1] <= 1:
            groups[-1].append(i)
        else:
            groups.append([i])
    depths = sorted(((float(ys[g].max()) - chord_y), g) for g in groups)
    if not depths:
        return None
    best_d, best_g = depths[-1]
    if best_d < MIN_DEFECT_DEPTH_PX:
        # 无显著凹痕：退化为 P3 上方段内最深处（凹腔整体在 P3 下方时触发）
        warnings.warn(
            f"P3 上方外轮廓无显著凹痕（最深 {best_d:.1f}px < {MIN_DEFECT_DEPTH_PX:.0f}px），"
            "P4 退化为该段最深处，请人工核对（CLAUDE.md §4）",
            UserWarning, stacklevel=2,
        )
        i = int(np.argmax(ys))
        return above[i].astype(np.float64)
    # 凹痕平台取均值作为谷底（真实数据凹痕底常为相邻双点）
    return above[best_g].mean(axis=0).astype(np.float64)


# ==============================================================================
# 第 3 步 + 总编排：calculate_aw
# ==============================================================================
def calculate_aw(outer_points, inner_points, return_debug: bool = False):
    """
    计算压接端子的支撑角 αw（CLAUDE.md §3 完整流程，P3P4 连线法）。

    参数:
        outer_points: 外轮廓 crimp_border 点集（Nx2，像素坐标）
        inner_points: 内轮廓 copper_strands 点集（Nx2，像素坐标）
        return_debug: True 时返回 (αw, debug_dict)，debug_dict 包含摆正后点集、
                      P3/P4、中心线等中间量（供可视化与诊断使用）
    返回:
        return_debug=False: 支撑角 αw（度，0° ≤ αw ≤ 90°），即直线 P3→P4 与
            垂直中心线 (0, -1) 的无符号锐夹角；无法计算（内轮廓无 V 型槽或
            外轮廓无凹陷）时返回 None 并发出警告。
        return_debug=True:  (αw, debug_dict)，其中 debug_dict 键：
            outer_aligned / inner_aligned: 摆正后的外/内轮廓点集（Nx2 float）
            p1 / p2:     V 槽两肩坐标（诊断保留，无缺陷时为 None，摆正后坐标系）
            p3:          铜芯尖端 = 两个 V 槽之间的最高处（无缺陷时 None，摆正后坐标系）
            p4:          外层凹陷最低点 = P3 上方的外轮廓最凹陷处（无缺陷时 None，摆正后坐标系）
            centerline_x: 垂直中心线 X 坐标（摆正后坐标系）
            tilt_deg:    第0步检测到的原始倾角 ψ
            center:      第0步旋转中心（外轮廓质心，用于将 P3/P4 逆旋转回原图坐标）
            height_diff: 摆正验证的左右高度差（像素）

    流程:
        第0步 水平摆正：外轮廓 minAreaRect 求倾角 ψ → 内外轮廓绕外轮廓质心旋转 -ψ
                （旋转中心选质心的原因：刚体旋转下旋转中心位置不影响摆正结果，
                  任意中心旋转同一角度均等效，选质心仅使坐标不发生大幅漂移）
        第1步 垂直中心线：摆正后外轮廓最左/最右 X 均值（黄色中垂线，方向 (0, -1)）
        第2步 凸包缺陷：内/外轮廓各自 convexHull + convexityDefects，
               取"深度最大 且 开口朝上（两肩在 far 点之上）"的缺陷：
               内轮廓：两肩之间的轮廓段内定位两个 V 槽之间的最高处 = 铜芯尖端 P3
               外轮廓：缺陷段内定位 P3 上方（y < P3.y）距弦最深的局部谷底 = P4
        第3步 角度：αw = 直线 P3→P4 与垂直中心线方向 (0, -1) 的无符号锐夹角
               αw = atan2(|P4x - P3x|, |P4y - P3y|)
               （atan2(|vx|, |vy|) 即向量与垂直方向的锐夹角，免去 acos 数值截断）
    """
    outer = ensure_ccw(np.asarray(outer_points, dtype=np.float32))
    inner = ensure_ccw(np.asarray(inner_points, dtype=np.float32))

    # ---- 第0步：水平摆正 ----
    psi, info = _tilt_angle_deg(outer)
    if abs(psi) > MAX_TILT_DEG:
        warnings.warn(
            f"倾斜角 {psi:.1f}° 超过 {MAX_TILT_DEG:.0f}°，请检查外轮廓是否受毛刺干扰（CLAUDE.md §4）",
            UserWarning, stacklevel=2,
        )
    # 旋转中心 = 外轮廓质心（顶点均值近似面积质心；中心选择不影响摆正，见 docstring）
    center = outer.mean(axis=0)
    outer_aligned = _rotate_about(outer, center, psi)
    inner_aligned = _rotate_about(inner, center, psi)

    # ---- 摆正验证：左右高度差应接近 0（CLAUDE.md 第0步第3条）----
    _, outer_h = _bbox_size(outer_aligned)
    diff = _height_diff_left_right(outer_aligned, center[0])
    if diff > max(HEIGHT_DIFF_TOL_PX, outer_h * HEIGHT_DIFF_TOL_RATIO):
        warnings.warn(
            f"摆正后外轮廓左右高度差 {diff:.1f}px 超出容差，摆正结果可能不可靠", UserWarning, stacklevel=2,
        )

    # ---- 第1步：垂直中心线（黄色中垂线）----
    cx = _centerline_x(outer_aligned)  # 方向向量恒为 (0, -1)，cx 仅作诊断输出

    # ---- 第2步：凸包缺陷定位 P3（内轮廓两 V 槽之间的最高处）与 P4（外轮廓凹陷最低点）----
    aw, p1, p2, p3, p4 = None, None, None, None, None
    inner_defect = _find_top_notch(inner_aligned)
    if inner_defect is None:
        warnings.warn(
            "内轮廓未找到合格缺陷（无 V 型槽或缺陷深度过小），判定压接不良或无需计算（CLAUDE.md §4）",
            UserWarning, stacklevel=2,
        )
    else:
        si, ei, _fi, _depth = inner_defect
        p1 = inner_aligned[si].astype(np.float64)   # V 槽两肩（诊断保留）
        p2 = inner_aligned[ei].astype(np.float64)
        # P3 = 铜芯尖端 = 两肩之间轮廓段内、两个 V 槽之间的最高处
        p3 = _find_ridge_between_notches(inner_aligned, si, ei)
        if p3 is None:
            warnings.warn(
                "内轮廓顶部未找到两个 V 槽之间的凸起（单 V 槽或峰不显著），无法定位铜芯尖端 P3（CLAUDE.md §4）",
                UserWarning, stacklevel=2,
            )
        else:
            # P4 = P3 上方的外轮廓的最凹陷处（第三版定义，见 _find_p4_above_p3）
            p4 = _find_p4_above_p3(outer_aligned, p3)
            if p4 is None:
                warnings.warn(
                    "外轮廓在 P3 上方未找到凹陷（无顶部凹腔或凹痕过浅），无法定位 P4（CLAUDE.md §4）",
                    UserWarning, stacklevel=2,
                )
                p3 = None  # P4 缺失则整体无法计算，P3 一并置空
            else:
                # ---- 第3步：计算支撑角 ----
                # αw = 直线 P3→P4 与垂直中心线方向 (0,-1) 的无符号锐夹角。
                # 物理含义：铜芯尖端 → 外壳凹腔底的连线，压接越正越接近竖直（αw → 0°）。
                # atan2(|Δx|, |Δy|) ∈ [0°, 90°]，与连线指向朝上/朝下无关。
                aw = float(np.rad2deg(np.arctan2(abs(p4[0] - p3[0]), abs(p4[1] - p3[1]))))

    if return_debug:
        return aw, {
            "outer_aligned": outer_aligned,    # 摆正后外轮廓点集（Nx2 float）
            "inner_aligned": inner_aligned,    # 摆正后内轮廓点集（Nx2 float）
            "p1": p1,                          # 内轮廓缺陷起点 = V 槽左肩（诊断保留，None 见上）
            "p2": p2,                          # 内轮廓缺陷终点 = V 槽右肩（诊断保留，None 见上）
            "p3": p3,                          # 铜芯尖端 = 两 V 槽之间的最高处（无法计算时 None）
            "p4": p4,                          # 外层凹陷最低点 = P3 上方的外轮廓最凹陷处（无法计算时 None）
            "centerline_x": cx,                # 垂直中心线 X 坐标
            "tilt_deg": psi,                   # 第0步检测到的原始倾角
            "center": center,                  # 第0步旋转中心（外轮廓质心）
            "height_diff": diff,               # 摆正验证：左右高度差（像素）
        }
    return aw


# ==============================================================================
# 命令行入口：批量处理 data/ 下的 Labelme JSON，仅打印文本坐标（不读任何图片）
# ==============================================================================
def _points_to_original(points, center, psi):
    """
    将摆正后坐标系的点逆旋转回原始图像坐标系（供人工对照原图核验坐标）。

    摆正时执行 p' = R_vis(-ψ)(p - center) + center（见 _rotate_about），
    故逆变换为 p = R_vis(ψ)(p' - center) + center = _rotate_about(p', center, -ψ)。
    """
    return _rotate_about(np.asarray(points, dtype=np.float64), center, -psi)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Windows 控制台默认 GBK，强制 UTF-8 输出避免中文乱码
    sys.stdout.reconfigure(encoding="utf-8")

    from data_loader import load_all, load_contours  # 同目录模块（src/）

    # 定位数据目录：优先项目根下的 data/，其次上级目录 ../data（实际数据存放处）
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    if not data_dir.is_dir():
        data_dir = project_root.parent / "data"
    if not data_dir.is_dir():
        print(f"[ERROR] 未找到数据目录，已尝试: {project_root / 'data'} 与 {project_root.parent / 'data'}")
        sys.exit(1)

    results, errors = load_all(data_dir)
    if errors:
        for err in errors:
            print(f"[SKIP] {err}")

    print(f"共 {len(results)} 个 JSON 参与计算，数据目录: {data_dir}")
    print("格式: [P3(x,y), P4(x,y), αw°]（坐标为原始图像坐标系，保留 1 位小数）")
    for name in sorted(results):
        outer, inner = results[name]
        aw, dbg = calculate_aw(outer, inner, return_debug=True)
        if aw is None:
            print(f"{name} | 无法计算（内轮廓无 V 型槽或外轮廓无凹陷）")
            continue
        # 摆正坐标系 → 原始图像坐标系，供人工直接对照原图核验
        p3 = _points_to_original(dbg["p3"], dbg["center"], dbg["tilt_deg"])
        p4 = _points_to_original(dbg["p4"], dbg["center"], dbg["tilt_deg"])

        def fmt(p):
            return f"({p[0]:.1f}, {p[1]:.1f})"

        print(f"{name} | [P3{fmt(p3)}, P4{fmt(p4)}, {aw:.2f}°]")

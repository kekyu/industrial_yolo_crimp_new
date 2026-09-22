# -*- coding: utf-8 -*-
"""
data_loader.py 的单元测试（CLAUDE.md §5 测试要求）

用法：
    python -m pytest tests/test_data_loader.py -v
    python tests/test_data_loader.py        # 无 pytest 环境时直接运行

测试数据说明：
    data/ 目录暂无真实标注，使用 tests/fixtures/sample_terminal.json 模拟数据验证：
    - crimp_border：12 点宽扁端子外轮廓
    - copper_strands：12 点内轮廓（顶部带 V 型槽，供后续几何步骤复用）
"""

import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

# Windows 控制台默认 GBK 编码，统一 stdout 为 UTF-8 避免中文 print 乱码
sys.stdout.reconfigure(encoding="utf-8")

# 将项目根目录加入 sys.path，保证 pytest 与直接运行均可导入 src 模块
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import (
    LABEL_BORDER,
    LABEL_STRANDS,
    extract_points,
    load_all,
    load_contours,
    read_json_file,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_terminal.json"


# ---------------------------------------------------------------- 用例 1：主流程
def test_load_contours_shape_and_dtype():
    """读取模拟 JSON：验证返回两个点集，形状 Nx2、dtype float32，并打印 Shape"""
    outer, inner = load_contours(FIXTURE)

    # 打印点集形状（用户要求的可观察输出）
    print(f"\n[test_load_contours] crimp_border  shape = {outer.shape}, dtype = {outer.dtype}")
    print(f"[test_load_contours] copper_strands shape = {inner.shape}, dtype = {inner.dtype}")

    # 形状与 dtype 校验
    for pts, name in ((outer, "crimp_border"), (inner, "copper_strands")):
        assert pts.ndim == 2 and pts.shape[1] == 2, f"{name} 应为 Nx2，实际 {pts.shape}"
        assert pts.shape[0] >= 3, f"{name} 点数不足 3"
        assert pts.dtype == np.float32, f"{name} dtype 应为 float32，实际 {pts.dtype}"

    # 坐标与 JSON 源数据一致（模拟数据为整数坐标，float32 转换后应相等）
    with open(FIXTURE, "r", encoding="utf-8") as f:
        raw = json.load(f)
    raw_border = np.asarray(raw["shapes"][0]["points"], dtype=np.float32)
    raw_strands = np.asarray(raw["shapes"][1]["points"], dtype=np.float32)
    np.testing.assert_array_equal(outer, raw_border)
    np.testing.assert_array_equal(inner, raw_strands)


# ---------------------------------------------------------------- 用例 2：单点集提取
def test_extract_points_missing_label_returns_none():
    """shapes 中无指定 label 时返回 None"""
    assert extract_points([{"label": "crimp_border", "points": [[1, 2], [3, 4], [5, 6]]}],
                          LABEL_STRANDS) is None


# ---------------------------------------------------------------- 用例 3：缺少必需标注
def test_missing_label_raises():
    """JSON 缺少 copper_strands 时抛出 ValueError，且错误信息含缺失 label 名"""
    with tempfile.TemporaryDirectory() as tmp:
        bad_json = Path(tmp) / "missing_strands.json"
        bad_json.write_text(json.dumps({
            "shapes": [{"label": "crimp_border", "points": [[0, 0], [10, 0], [10, 10]]}],
            "imagePath": "x.png", "imageWidth": 100, "imageHeight": 100,
        }), encoding="utf-8")
        try:
            load_contours(bad_json)
            assert False, "应当抛出 ValueError"
        except ValueError as e:
            assert "copper_strands" in str(e), f"错误信息应指明缺失的 label: {e}"


# ---------------------------------------------------------------- 用例 4：文件不存在
def test_file_not_found_raises():
    """不存在的路径抛出 FileNotFoundError"""
    try:
        load_contours(Path("no_such_dir") / "nope.json")
        assert False, "应当抛出 FileNotFoundError"
    except FileNotFoundError:
        pass


# ---------------------------------------------------------------- 用例 5：label 别名兼容
def test_label_alias_space_names():
    """真实数据用空格命名 'crimp border'/'copper strands'（非规范下划线名）→ 按别名加载成功并警告"""
    with tempfile.TemporaryDirectory() as tmp:
        alias_json = Path(tmp) / "alias.json"
        alias_json.write_text(json.dumps({
            "shapes": [
                {"label": "crimp border", "points": [[0, 0], [10, 0], [10, 10]]},
                {"label": "copper strands", "points": [[2, 2], [4, 2], [4, 4]]},
            ],
            "imagePath": "x.png", "imageWidth": 100, "imageHeight": 100,
        }), encoding="utf-8")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            outer, inner = load_contours(alias_json)
        assert outer.shape == (3, 2) and inner.shape == (3, 2), "别名 label 应能加载"
        assert any("crimp border" in str(w.message) for w in caught), "非规范别名应警告"
        print(f"\n[test_label_alias] 空格命名 label 加载成功: outer {outer.shape}, inner {inner.shape}")


# ---------------------------------------------------------------- 用例 6：批量加载
def test_load_all_batch_isolates_errors():
    """批量加载：单个文件失败不中断，坏文件进入 errors 列表"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # 一个合法文件：复制 fixture 内容
        with open(FIXTURE, "r", encoding="utf-8") as f:
            good = json.load(f)
        (tmp_path / "good.json").write_text(json.dumps(good), encoding="utf-8")
        # 一个残缺文件：缺 crimp_border
        (tmp_path / "bad.json").write_text(json.dumps({
            "shapes": [{"label": "copper_strands", "points": [[0, 0], [10, 0], [10, 10]]}],
            "imagePath": "x.png",
        }), encoding="utf-8")

        results, errors = load_all(tmp_path)
        assert "good.json" in results, "合法文件应被加载"
        assert "bad.json" not in results, "残缺文件不应进入结果"
        assert len(errors) == 1 and "bad.json" in errors[0], f"errors 应记录坏文件: {errors}"
        print(f"\n[test_load_all] 加载成功 {len(results)} 个, 失败 {len(errors)} 个: {errors[0]}")


# ---------------------------------------------------------------- 直接运行入口
if __name__ == "__main__":
    # 无 pytest 环境时逐个执行用例并汇总结果
    cases = [
        test_load_contours_shape_and_dtype,
        test_extract_points_missing_label_returns_none,
        test_missing_label_raises,
        test_file_not_found_raises,
        test_label_alias_space_names,
        test_load_all_batch_isolates_errors,
    ]
    passed = 0
    for case in cases:
        try:
            case()
            print(f"PASS  {case.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {case.__name__}: {e}")
    print(f"\n{passed}/{len(cases)} 个用例通过")
    sys.exit(0 if passed == len(cases) else 1)

# -*- coding: utf-8 -*-
import json
from pathlib import Path

import numpy as np
import pytest

import config
import loader


def test_load_labelme_real_file():
    f = sorted(config.LABELME_DIR.glob("*.json"))[0]
    s = loader.load_labelme(f, image_dir=config.IMAGE_DIR)
    assert s.name == f.stem
    assert s.points.ndim == 2 and s.points.shape[1] == 2
    assert len(s.points) >= 3
    assert s.image_width == 1027
    assert s.image_height == 770
    assert s.image_path is not None and s.image_path.exists()


def test_load_labelme_picks_crimp_border_not_strands():
    f = sorted(config.LABELME_DIR.glob("*.json"))[0]
    raw = json.loads(f.read_text(encoding="utf-8"))
    expected = len([s for s in raw["shapes"] if s["label"] == config.CRIMP_LABEL][0]["points"])
    s = loader.load_labelme(f)
    assert len(s.points) == expected


def test_load_labelme_missing_crimp_border(tmp_path):
    p = tmp_path / "only_strands.json"
    p.write_text(json.dumps({
        "shapes": [{"label": config.STRANDS_LABEL, "points": [[0, 0], [1, 0], [1, 1]]}],
        "imageWidth": 10, "imageHeight": 10,
    }), encoding="utf-8")
    with pytest.raises(loader.SampleError) as e:
        loader.load_labelme(p)
    assert e.value.status == "missing_crimp_border"


def test_load_labelme_too_few_points(tmp_path):
    p = tmp_path / "tiny.json"
    p.write_text(json.dumps({
        "shapes": [{"label": config.CRIMP_LABEL, "points": [[0, 0], [1, 1]]}],
        "imageWidth": 10, "imageHeight": 10,
    }), encoding="utf-8")
    with pytest.raises(loader.SampleError) as e:
        loader.load_labelme(p)
    assert e.value.status == "too_few_points"


def test_load_labelme_missing_image_returns_none_path(tmp_path):
    p = tmp_path / "nofoto.json"
    p.write_text(json.dumps({
        "shapes": [{"label": config.CRIMP_LABEL, "points": [[0, 0], [9, 0], [9, 9]]}],
        "imageWidth": 10, "imageHeight": 10,
    }), encoding="utf-8")
    s = loader.load_labelme(p, image_dir=tmp_path)
    assert s.image_path is None       # 找不到底图不该报错，只是没有核对图
    assert s.points.shape == (3, 2)


def test_load_yolo_txt_real_file():
    f = sorted(config.LABELS_DIR.glob("*.txt"))[0]
    s = loader.load_yolo_txt(f, image_dir=config.IMAGE_DIR, labelme_dir=config.LABELME_DIR)
    assert s.name == f.stem
    assert len(s.points) >= 3
    # 归一化坐标还原成像素后必须落在图像范围内
    assert s.points[:, 0].min() >= 0 and s.points[:, 0].max() <= 1027
    assert s.points[:, 1].min() >= 0 and s.points[:, 1].max() <= 770


def test_load_yolo_txt_matches_labelme_point_count():
    # txt 和 json 是同一次标注导出的，crimp border 的点数必须一致
    txt = sorted(config.LABELS_DIR.glob("*.txt"))[0]
    js = config.LABELME_DIR / (txt.stem + ".json")
    assert js.exists()
    raw = json.loads(js.read_text(encoding="utf-8"))
    expected = len([s for s in raw["shapes"] if s["label"] == config.CRIMP_LABEL][0]["points"])
    s = loader.load_yolo_txt(txt, labelme_dir=config.LABELME_DIR)
    assert len(s.points) == expected


def test_load_yolo_txt_uses_class_id_1_for_crimp():
    # class_id 1 = crimp border。构造一个只有 class 0 的文件，必须报 missing。
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.txt"
        p.write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n", encoding="utf-8")
        with pytest.raises(loader.SampleError) as e:
            loader.load_yolo_txt(p, image_size=(100, 100))
        assert e.value.status == "missing_crimp_border"


def test_load_yolo_txt_missing_image_size():
    # DEFAULT_IMAGE_SIZE 拿不到、又没同名 json 时，必须报 missing_image_size
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.txt"
        p.write_text("1 0.1 0.1 0.2 0.1 0.2 0.2\n", encoding="utf-8")
        with pytest.raises(loader.SampleError) as e:
            loader.load_yolo_txt(p, image_size=None, default_size=None)
        assert e.value.status == "missing_image_size"

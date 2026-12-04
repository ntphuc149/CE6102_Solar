from pathlib import Path

import numpy as np
import pytest

from pvdet.yolo_data import (obb_label_to_points, shape_to_quad, shapes_to_label_lines,
                             write_lists_and_yamls)

W, H = 200, 100
SQ = [[20, 10], [120, 10], [120, 60], [20, 60]]  # clockwise on screen, starts top-left


def shape(points, label="solar_panel"):
    return {"label": label, "points": points}


def test_four_vertex_roundtrip_and_all_labels_class0():
    shapes = [shape(SQ), shape([[130, 10], [190, 10], [190, 50], [130, 50]], "crack")]
    lines = shapes_to_label_lines(shapes, W, H)
    assert [ln.split()[0] for ln in lines] == ["0", "0"]
    pts = obb_label_to_points(lines[0], W, H)
    assert np.allclose(pts, SQ, atol=W * 1e-6)


def test_winding_and_start_vertex_are_canonical():
    ccw_rotated = [SQ[2], SQ[1], SQ[0], SQ[3]]  # counter-clockwise, arbitrary start
    quad, kind = shape_to_quad(ccw_rotated, W, H)
    assert kind == "ok"
    assert np.allclose(quad, SQ)


def test_non_four_vertex_becomes_min_area_rect():
    tri = [[20, 10], [120, 10], [20, 60]]
    quad, kind = shape_to_quad(tri, W, H)
    assert kind == "rect" and quad.shape == (4, 2)
    assert np.allclose(sorted(quad.min(0)), [10, 20]) and np.allclose(sorted(quad.max(0)), [60, 120])
    quad, kind = shape_to_quad(SQ + [[70, 62]], W, H)  # 5 vertices
    assert kind == "rect" and quad.shape == (4, 2)


def test_two_point_box_expanded():
    quad, kind = shape_to_quad([[20, 10], [120, 60]], W, H)
    assert kind == "rect2" and np.allclose(quad, SQ)


def test_clipping_and_normalisation():
    lines = shapes_to_label_lines([shape([[-10, -5], [210, -5], [210, 120], [-10, 120]])], W, H)
    v = np.array(lines[0].split()[1:], dtype=float)
    assert v.min() == 0 and v.max() == 1
    assert len(v) == 8


def test_degenerate_and_duplicates_dropped():
    stats: dict = {}
    shapes = [shape([[10, 10], [11, 10], [11, 11], [10, 11]]),  # 1 px^2
              shape([[10, 10], [50, 10], [90, 10], [130, 10]]),  # zero area
              shape(SQ), shape(SQ)]
    lines = shapes_to_label_lines(shapes, W, H, stats)
    assert len(lines) == 1
    assert stats["dropped"] == 2 and stats["duplicate"] == 1


def test_lists_and_yamls(tmp_path: Path):
    ids = [f"train_{i:04d}" for i in range(6)]
    folds = {"fold_frame": [0, 1, 2, 0, 1, 2], "fold_group": [0, 0, 1, 1, 2, 2]}
    write_lists_and_yamls(tmp_path, "EO", ids, folds)
    lists, yamls = tmp_path / "EO" / "lists", tmp_path / "EO" / "yaml"
    read = lambda p: p.read_text(encoding="utf-8").split()  # noqa: E731
    assert len(read(lists / "all.txt")) == 6
    val = read(lists / "fold_frame_fold1_val.txt")
    train = read(lists / "fold_frame_fold1_train.txt")
    assert [Path(p).stem for p in val] == ["train_0001", "train_0004"]
    assert len(train) == 4 and not set(train) & set(val)
    assert all(p.endswith(".jpg") and "\\" not in p and Path(p).is_absolute() for p in val + train)
    y = (yamls / "fold_group_fold2.yaml").read_text(encoding="utf-8")
    assert "0: module" in y and "fold_group_fold2_val.txt" in y and "\\" not in y
    full = (yamls / "full.yaml").read_text(encoding="utf-8")
    assert "lists/all.txt" in full and "fold_burst_fold0_val.txt" in full


TRAIN = Path(__file__).resolve().parents[1] / "Datasets/Stage 1/9_16_train_set/9_16_train_set/train"


@pytest.mark.skipif(not TRAIN.exists(), reason="train data not available")
def test_real_frame_roundtrip():
    import json
    with open(TRAIN / "EO/label/train_0001.json", encoding="utf-8") as f:
        d = json.load(f)
    lines = shapes_to_label_lines(d["shapes"], d["imageWidth"], d["imageHeight"])
    assert 0 < len(lines) <= len(d["shapes"])
    assert all(len(ln.split()) == 9 for ln in lines)

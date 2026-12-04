import json

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from pvdet.crops import BalancedSampler, CropDataset, balanced_sampler, build_meta
from pvdet.rectify import order_quad

W, H = 160, 120


def write_frame(root, mod, fid, shapes, gray=False):
    (root / mod / "label").mkdir(parents=True, exist_ok=True)
    (root / mod / "image").mkdir(parents=True, exist_ok=True)
    img = np.random.default_rng(0).integers(0, 255, (H, W, 3), dtype=np.uint8)
    if gray:
        img[..., 1] = img[..., 2] = img[..., 0]
    cv2.imwrite(str(root / mod / "image" / f"{fid}.jpg"), img)
    (root / mod / "label" / f"{fid}.json").write_text(
        json.dumps({"shapes": shapes, "imageWidth": W, "imageHeight": H}), encoding="utf-8")


def sh(label, x0, y0, x1, y1, scramble=False):
    pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return {"label": label, "points": pts[::-1] if scramble else pts}


@pytest.fixture
def toy(tmp_path):
    root = tmp_path / "train"
    write_frame(root, "EO", "train_0001", [sh("solar_panel", 10, 10, 60, 90, True), sh("crack", 80, 10, 140, 100)])
    write_frame(root, "EO", "train_0002", [sh("solar_panel", 10, 10, 60, 90), sh("hotspot", 80, 10, 140, 100)])
    write_frame(root, "IR", "train_0001", [sh("hotspot", 10, 10, 60, 90)], gray=True)
    write_frame(root, "IR", "train_0002", [sh("solar_panel", 10, 10, 60, 90), sh("solar_panel", 80, 10, 140, 100)])
    folds = tmp_path / "folds.csv"
    folds.write_text("frame_id,group,has_crack,has_hotspot,fold_frame,burst_id,fold_burst,fold_group\n"
                     "train_0001,G04,True,True,0,7,1,2\ntrain_0002,G01,False,False,1,8,0,3\n", encoding="utf-8")
    return root, folds


def test_build_meta_filters_by_modality_and_orders_quads(toy):
    root, folds = toy
    meta, stats = build_meta(root, folds, "EO")
    assert list(meta.crop_id) == ["train_0001_0", "train_0001_1", "train_0002_0"]   # hotspot shape dropped
    assert stats["other_modality:hotspot"] == 1
    assert list(meta.label) == ["solar_panel", "crack", "solar_panel"] and list(meta.y) == [0, 1, 0]
    q = np.array(json.loads(meta.quad[0]))                                           # was given counter-clockwise
    assert np.allclose(q, order_quad(q), atol=1e-2)
    assert np.linalg.norm(q[1] - q[0]) < np.linalg.norm(q[3] - q[0])                 # portrait
    r = meta.iloc[1]
    assert (r.group, r.burst_id, r.fold_frame, r.fold_burst, r.fold_group, r.img_w, r.img_h) == ("G04", 7, 0, 1, 2, W, H)
    assert "\\" not in r.img_path and r.img_path.endswith("EO/image/train_0001.jpg")
    imeta, _ = build_meta(root, folds, "IR")
    assert imeta.y.tolist() == [1, 0, 0] and imeta.label[0] == "hotspot"
    assert list(imeta.columns) == list(meta.columns)


def test_dataset_shapes_dtypes_and_eval_determinism(toy):
    root, folds = toy
    meta, _ = build_meta(root, folds, "EO")
    ds = CropDataset(meta, "EO", out_hw=(64, 40), train=False)
    x, y = ds[1]
    assert x.shape == (3, 64, 40) and x.dtype == torch.float32 and y.dtype == torch.float32 and y.item() == 1.0
    assert torch.equal(x, ds[1][0])
    assert x.abs().max() < 4                                                          # ImageNet-normalised, not 0..255


def test_train_mode_augments_and_is_seeded(toy):
    root, folds = toy
    meta, _ = build_meta(root, folds, "EO")
    a, b = CropDataset(meta, "EO", (64, 40), train=True, seed=1), CropDataset(meta, "EO", (64, 40), train=True, seed=1)
    assert torch.equal(a[0][0], b[0][0])                                              # same seed/epoch -> same augmentation
    assert not torch.equal(a[0][0], a[0][0])                                          # successive draws differ
    a.set_epoch(1)
    assert not torch.equal(a[0][0], b[0][0])
    ev = CropDataset(meta, "EO", (64, 40), train=False)
    assert not torch.equal(ev[0][0], CropDataset(meta, "EO", (64, 40), train=True, seed=1)[0][0])


def test_ir_frames_are_gray_and_cache_is_bounded(toy):
    root, folds = toy
    meta, _ = build_meta(root, folds, "IR")
    ds = CropDataset(meta, "IR", (64, 40), cache=1, mean=(0, 0, 0), std=(1, 1, 1))
    for i in range(len(ds)):
        x, _ = ds[i]
        assert torch.allclose(x[0], x[1]) and torch.allclose(x[1], x[2])
    assert len(ds._cache) == 1


def test_balanced_sampler_counts_and_epoch_variation():
    meta = pd.DataFrame({"y": [1] * 5 + [0] * 200})
    s = balanced_sampler(meta, neg_per_pos=10, seed=3)
    idx = list(s)
    assert len(idx) == len(s) == 55
    assert sum(i < 5 for i in idx) == 5 and len(set(idx)) == 55                       # all positives, distinct negatives
    s.set_epoch(1)
    assert set(s) != set(idx) and sorted(i for i in s if i < 5) == list(range(5))
    t = BalancedSampler(meta.y.to_numpy(), 2, num_samples=30)
    j = list(t)
    assert len(j) == 30 and sum(i < 5 for i in j) == 10 and sum(i >= 5 for i in j) == 20   # positives oversampled
    with pytest.raises(ValueError):
        balanced_sampler(pd.DataFrame({"y": [0, 0]}), 1)

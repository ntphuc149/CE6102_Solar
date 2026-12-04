import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pvdet.features import (auroc_ap_f1, frame_context, knn_score, load_features, normalize, patch_knn_score,
                            subsample_bank)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import feature_experiments as fe  # noqa: E402


def blobs(rng, n, d=16, shift=0.0, centers=3):
    c = rng.normal(size=(centers, d)) * 3
    x = c[rng.integers(0, centers, n)] + rng.normal(size=(n, d)) * 0.3
    x[:, 0] += shift
    return x.astype(np.float32), c


def test_knn_score_separates_positives():
    rng = np.random.default_rng(0)
    bank, c = blobs(rng, 300)
    norm = c[rng.integers(0, 3, 50)] + rng.normal(size=(50, 16)) * 0.3
    pos = rng.normal(size=(20, 16)) * 3
    s = knn_score(np.concatenate([norm, pos]), bank, k=5, device="cpu")
    y = np.r_[np.zeros(50), np.ones(20)]
    assert auroc_ap_f1(y, s)["auroc"] > 0.95


def test_knn_exclusion_ids():
    x = torch.eye(4)
    s = knn_score(x, x, k=1, device="cpu", query_ids=[0, 1, 2, 3], bank_ids=[0, 1, 2, 3])
    assert np.allclose(s, 1.0)                                  # self excluded: orthogonal neighbours
    assert np.allclose(knn_score(x, x, k=1, device="cpu"), 0.0)


def test_frame_context_excludes_self():
    emb = torch.tensor([[1.0], [3.0], [5.0], [100.0], [7.0]])
    fr = ["a", "a", "a", "b", "c"]
    mean = frame_context(emb, fr, "mean")
    assert mean[:3, 0].tolist() == [4.0, 3.0, 2.0]
    med = frame_context(emb, fr, "median")
    assert med[:3, 0].tolist() == [3.0, 1.0, 1.0]               # lower middle of the 2 others
    # single-crop frames -> global statistic over all crops (documented fallback)
    assert med[3, 0] == emb.median().item() and mean[4, 0] == pytest.approx(emb.mean().item())
    assert frame_context(emb, fr, "mean", exclude_self=False)[0, 0] == 3.0
    assert frame_context(emb[:, 0], fr, "median").shape == (5,)


def test_patch_knn_max_pooling():
    rng = np.random.default_rng(1)
    bank = rng.normal(size=(500, 8)).astype(np.float32) + 5
    grid = rng.normal(size=(4, 6, 8)).astype(np.float32) + 5
    grid[1, 2] = -5                                              # one anomalous patch in crop 1
    mx = patch_knn_score(grid, bank, device="cpu")
    mean3 = patch_knn_score(grid, bank, topk_patches=6, device="cpu")
    assert mx.argmax() == 1 and mx[1] > 1.5 > mx[0]
    assert mean3[1] < mx[1] and (mx >= mean3 - 1e-6).all()


def test_metrics_edge_cases():
    assert np.isnan(auroc_ap_f1([0, 0, 0], [1, 2, 3])["auroc"])
    assert np.isnan(auroc_ap_f1([], [])["ap"])
    m = auroc_ap_f1([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["auroc"] == 1 and m["ap"] == 1 and m["f1"] == 1 and m["rec_p50"] == 1
    assert auroc_ap_f1([0, 0, 0, 1], [1.0, 0.9, 0.8, 0.0])["rec_p50"] == 0.0
    assert np.isfinite(auroc_ap_f1([0, 1, 1], [np.nan, 1, 2])["ap"])


def test_subsample_bank_deterministic():
    x = torch.arange(100.0)[:, None].repeat(1, 4)
    i1, a = subsample_bank(x, 10, seed=3, return_idx=True)
    i2, _ = subsample_bank(x, 10, seed=3, return_idx=True)
    assert (i1 == i2).all() and len(set(i1)) == 10 and (a[:, 0] == torch.from_numpy(i1).float()).all()
    assert len(subsample_bank(x, 500)) == 100
    ic = subsample_bank(torch.randn(200, 16), 20, seed=0, method="coreset", return_idx=True)[0]
    assert len(set(ic)) == 20


def synth(seed=0, n_frames=60, per=8, d=12, gp=4):
    """Frames of `per` modules; normals ~ 3 clusters; 1/5 of frames hold one positive (shifted). folds = burst % 3."""
    rng = np.random.default_rng(seed)
    rows, cls, grid = [], [], []
    centers = rng.normal(size=(3, d)) * 3
    for f in range(n_frames):
        pos = f % 5 == 0
        scene = rng.normal(size=d) * 0.5
        for i in range(per):
            y = int(pos and i == 0)
            base = centers[rng.integers(0, 3)] + scene
            v = base + rng.normal(size=d) * 0.2 + (np.r_[4.0, np.zeros(d - 1)] if y else 0)
            g = base + rng.normal(size=(gp, d)) * 0.2
            if y:
                g[1] += np.r_[4.0, np.zeros(d - 1)]
            rows.append({"crop_id": f"f{f}_{i}", "frame_id": f"f{f}", "y": y, "group": "G04" if f % 2 else "G01",
                         "burst_id": f // 2, "fold_burst": (f // 2) % 3, "fold_frame": f % 3, "fold_group": f % 2})
            cls.append(v)
            grid.append(g)
    meta = pd.DataFrame(rows)
    cls = np.array(cls, np.float32)
    return meta, cls, cls + 0.1, np.array(grid, np.float32)


def args(**kw):
    d = dict(scheme="fold_burst", folds=[0, 1, 2], bank_size=100, patch_bank_size=300, k=3, patch_k=1, topk_patches=1,
             combo_max_train=200, device="cpu", seed=0, backbone_tag="synthetic", modality="EO")
    return Namespace(**{**d, **kw})


def test_end_to_end_synthetic(tmp_path):
    meta, cls, mean, grid = synth()
    a = args()
    res, oof = fe.run(a, fe.make_data(meta, cls, mean, grid))
    assert len(oof) == len(meta) and set(oof.fold) == {0, 1, 2}
    pooled = res[res.scope == "pooled"].set_index("method")
    for m in ("logreg_global", "knn_normal_global", "patch_knn_normal", "frame_rel_knn", "logreg_context",
              "combo_scores_lr", "combo_scores_gbt", "combo_full_lr"):
        assert pooled.loc[m, "auroc"] > 0.85, m
    assert set(res[res.scope == "group"].group) == {"G01", "G04"}
    pd.DataFrame({"crop_id": oof.crop_id, "y": oof.y, "prob": oof.logreg_global}).to_csv(tmp_path / "vp.csv", index=False)
    cm = fe.compare_val_probs(oof, str(tmp_path / "vp.csv"), ["logreg_global"])
    assert cm.loc[0, "spearman_vs_prob"] == pytest.approx(1.0)


def test_no_held_out_labels_or_bank_members():
    meta, cls, mean, grid = synth()
    d, a = fe.make_data(meta, cls, mean, grid), args()
    fold = meta.fold_burst.to_numpy()
    tr, va = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
    fe.check_no_leak(meta, "fold_burst", 0, tr, va, bank_idx=tr[meta.y.to_numpy()[tr] == 0], lab_idx=tr)
    with pytest.raises(AssertionError):
        fe.check_no_leak(meta, "fold_burst", 0, tr, va, bank_idx=va[:3])
    with pytest.raises(AssertionError):
        fe.check_no_leak(meta, "fold_burst", 0, tr, va, lab_idx=va[:3])
    with pytest.raises(AssertionError):
        fe.check_no_leak(meta, "fold_burst", 0, tr, va, bank_idx=tr[meta.y.to_numpy()[tr] == 1])
    # a held-out crop must never be in a bank: bank/patch-bank rows are drawn from train normals only
    rng = np.random.default_rng(0)
    normals = tr[meta.y.to_numpy()[tr] == 0]
    patches, ids = fe.make_patch_bank(a, d, normals, rng)
    assert set(ids) <= set(meta.burst_id[tr]) and not set(ids) & set(meta.burst_id[va])
    # train scores exclude the crop's own burst
    s_ex = fe.one_class_scores(a, d, tr[:20], normals, (patches, ids), True, "cpu")
    s_in = fe.one_class_scores(a, d, tr[:20], normals, (patches, ids), False, "cpu")
    assert (s_ex["knn"] > s_in["knn"] - 1e-9).all() and s_ex["knn"].mean() > s_in["knn"].mean()


def test_labels_do_not_change_when_heldout_flipped():
    """Scores for fold 0 must not depend on the labels of the held-out fold."""
    meta, cls, mean, grid = synth()
    a = args(folds=[0])
    r1 = fe.run_fold(a, fe.make_data(meta, cls, mean, grid), 0, "cpu")
    m2 = meta.copy()
    va = m2.fold_burst == 0
    m2.loc[va, "y"] = 1 - m2.loc[va, "y"]
    r2 = fe.run_fold(a, fe.make_data(m2, cls, mean, grid), 0, "cpu")
    for m in r1:
        if m not in ("val", "_C"):
            assert np.allclose(r1[m], r2[m], atol=1e-5), m


def test_load_features_subset(tmp_path):
    d = tmp_path / "EO" / "t"
    d.mkdir(parents=True)
    for n, shp in (("cls", (3, 4)), ("mean", (3, 4)), ("grid", (3, 6, 4))):
        np.save(d / f"{n}.npy", np.zeros(shp, np.float16))
    np.save(d / "rows.npy", np.array([0, 5, 9]))
    (d / "info.json").write_text('{"D": 4}', encoding="utf-8")
    f = load_features(tmp_path, "EO", "t")
    assert f["grid"].shape == (3, 6, 4) and f["rows"].tolist() == [0, 5, 9] and f["info"]["D"] == 4
    assert normalize(np.ones((2, 4), np.float16)).norm(dim=1).allclose(torch.ones(2))

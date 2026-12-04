import copy
import json
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("timm")
pytest.importorskip("sklearn")

from pvdet.classify_api import check_output  # noqa: E402
from pvdet.crops import CropDataset  # noqa: E402
from pvdet.features import frame_context  # noqa: E402
from pvdet.frozen import (FrozenClassifier, build_frozen, embed_cls_mean, fit_head, head_prob, head_softmax,  # noqa: E402
                          load_frozen, make_features, save_frozen)
from pvdet.preprocess import ir_to_gray3  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extract_features as ef  # noqa: E402
import train_frozen as tf  # noqa: E402

BACKBONE, HW, MARGIN = "vit_tiny_patch16_224", (64, 48), 0.1
N_FRAMES, PER_FRAME = 12, 5


def make_world(tmp: Path):
    """12 synthetic frames x 5 modules (module 0 of frames with i % 3 != 2 is 'defective': a bright blob)."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(N_FRAMES):
        img = (rng.random((200, 330, 3)) * 60).astype(np.uint8)
        cv2.imwrite(str(tmp / f"f{i}.png"), img)
        for j in range(PER_FRAME):
            x0, y0 = 10 + 62 * j, 20 + 4 * j
            quad = [[x0, y0], [x0 + 50, y0 + 2], [x0 + 48, y0 + 120], [x0 - 2, y0 + 118]]
            y = int(j == 0 and i % 3 != 2)
            if y:
                cv2.circle(img, (x0 + 25, y0 + 40), 14, (255, 255, 255), -1)
            rows.append({"crop_id": f"f{i}_{j}", "frame_id": f"f{i}", "shape_idx": j, "label": "crack" if y else "solar_panel",
                         "y": y, "group": "G0", "burst_id": i, "fold_burst": i % 3, "quad": json.dumps(quad),
                         "img_path": str(tmp / f"f{i}.png")})
        cv2.imwrite(str(tmp / f"f{i}.png"), img)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("frozen")
    meta = make_world(tmp)
    torch.manual_seed(0)
    model = build_frozen(BACKBONE, HW, pretrained=False)
    ds = CropDataset(meta, "EO", out_hw=HW, margin=MARGIN, train=False)
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    cls, mean, _ = ef.encode(model, x, (2, 2), 16)
    emb = embed_cls_mean(cls.half().float(), mean.half().float())          # fp16 files, as scripts/extract_features.py
    cats = np.array(["" if y == 0 else ("a" if f in ("f0", "f1", "f3", "f4", "f6") else "b") for f, y in
                     zip(meta.frame_id, meta.y)], dtype=object)
    cats[np.flatnonzero(meta.y == 1)[-1]] = "single"                          # a class with one training sample
    info = {"backbone": BACKBONE, "out_hw": list(HW), "margin": MARGIN, "mean": ds.mean, "std": ds.std, "pretrained": False,
            "tag": BACKBONE, "fraction": 1.0}
    return {"meta": meta, "emb": emb, "cats": cats, "info": info, "model": model, "tmp": tmp, "ds": ds}


def opts(**kw):
    o = dict(modality="EO", scheme="full", fold=0, features="context", C=1.0, cw="balanced", category=True, cat_C=1.0,
             cv=False, cv_scheme="fold_burst", seed=0, save_backbone=False)
    return Namespace(**{**o, **kw})


def trained(world, **kw):
    bundle, df = tf.run(world, opts(**kw))
    bundle["backbone_state_dict"] = world["model"].state_dict()
    return bundle, df


def frame_quads(world, i):
    m = world["meta"]
    r = m[m.frame_id == f"f{i}"]
    return cv2.imread(r.img_path.iloc[0]), [json.loads(q) for q in r.quad], r.index.to_numpy()


def test_embedding_matches_extraction(world):
    bundle, _ = trained(world)
    clf = FrozenClassifier(bundle, "cpu", model=world["model"])
    img, quads, idx = frame_quads(world, 4)
    assert np.allclose(clf.embed(img, quads).numpy(), world["emb"][idx].numpy(), atol=1e-5)
    # batching must not matter
    clf.batch = 2
    assert np.allclose(clf.embed(img, quads).numpy(), world["emb"][idx].numpy(), atol=1e-5)


def test_round_trip_matches_training_features(world, tmp_path):
    bundle, _ = trained(world, scheme="fold_burst", fold=2)
    save_frozen(bundle, tmp_path / "m.joblib")
    clf = load_frozen(tmp_path / "m.joblib", "cpu")
    assert clf.modality == "EO" and clf.categories == sorted(clf.categories) and "single" in clf.categories
    assert clf.out_hw == HW and clf.bundle["margin"] == MARGIN and clf.bundle["meta"]["scheme"] == "fold_burst"
    worst = 0.0
    for i in (0, 5, 9):
        img, quads, idx = frame_quads(world, i)
        out = check_output(clf.predict(img, quads), len(quads), len(clf.categories))
        X = make_features(world["emb"][idx], world["meta"].frame_id.to_numpy()[idx], "context")
        worst = max(worst, np.abs(out["prob"] - head_prob(bundle["binary"], X)).max(),
                    np.abs(out["cat_probs"] - head_softmax(bundle["category"], X)).max())
        assert np.allclose(out["cat_probs"].sum(1), 1)
    assert worst < 1e-4


def test_context_features_at_inference(world):
    bundle, _ = trained(world)
    clf = FrozenClassifier(bundle, "cpu", model=world["model"])
    img, quads, idx = frame_quads(world, 3)
    emb = clf.embed(img, quads)
    ctx = torch.stack([emb[[k for k in range(len(emb)) if k != i]].median(0).values for i in range(len(emb))])
    assert np.allclose(clf.design(emb), torch.cat([emb, emb - ctx], 1).numpy(), atol=1e-6)
    one = clf.design(emb[:1])                                              # one box: stored global median
    assert np.allclose(one[:, emb.shape[1]:], (emb[:1] - clf.global_median[None]).numpy(), atol=1e-6)
    p3 = clf.predict(img, quads)["prob"]
    p3b = clf.predict(img, quads[:3])["prob"]
    assert not np.allclose(p3[:3], p3b)                                    # context depends on the other boxes
    g = FrozenClassifier(trained(world, features="global")[0], "cpu", model=world["model"])
    assert g.design(emb).shape[1] == emb.shape[1]


def test_zero_and_one_box(world):
    bundle, _ = trained(world)
    clf = FrozenClassifier(bundle, "cpu", model=world["model"])
    img, quads, _ = frame_quads(world, 1)
    k = len(clf.categories)
    z = clf.predict(img, [])
    assert z["prob"].shape == (0,) and z["cat_probs"].shape == (0, k)
    o = check_output(clf.predict(img, quads[:1]), 1, k)
    assert o["prob"].shape == (1,) and o["cat_probs"].shape == (1, k)
    nocat = FrozenClassifier(trained(world, category=False)[0], "cpu", model=world["model"])
    assert nocat.categories == [] and nocat.predict(img, quads)["cat_probs"] is None
    assert nocat.predict(img, [])["cat_probs"] is None


def test_deterministic_and_ir_gray_conversion(world):
    bundle, _ = trained(world)
    clf = FrozenClassifier(bundle, "cpu", model=world["model"])
    img, quads, _ = frame_quads(world, 6)
    assert np.array_equal(clf.predict(img, quads)["prob"], clf.predict(img, quads)["prob"])
    b = copy.deepcopy(bundle)
    b["modality"] = "IR"
    ir = FrozenClassifier(b, "cpu", model=world["model"])
    colour = img.copy()
    colour[..., 2] = np.clip(colour[..., 2].astype(int) + 40, 0, 255).astype(np.uint8)    # colormap-like image
    assert np.array_equal(ir.predict(colour, quads)["prob"], ir.predict(ir_to_gray3(colour), quads)["prob"])


def test_cv_threshold_and_columns(world):
    bundle, df = trained(world, cv=True, cv_scheme="fold_burst")
    assert list(df.columns[:5]) == ["crop_id", "y", "group", "fold", "prob"] and df.prob.notna().all()
    assert {"cat_true", "p_a", "p_b", "p_single"} <= set(df.columns)
    assert bundle["meta"]["threshold_source"].startswith("oof_all_folds") and 0 < bundle["threshold"] <= 1
    assert np.allclose(df.loc[df.p_a.notna(), ["p_a", "p_b", "p_single"]].sum(1), 1)
    assert tf.best_f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) in (0.35, 0.4, 0.8)


def test_no_held_out_information_in_fold_model(world):
    """Changing the held-out fold (features, labels, categories) must not change coefficients, C, median or threshold."""
    o = opts(scheme="fold_burst", fold=1, cv=True, C=None)
    b1, _ = tf.run(world, o)
    w2 = dict(world)
    held = (world["meta"].fold_burst == 1).to_numpy()
    meta2 = world["meta"].copy()
    meta2.loc[held, "y"] = 1 - meta2.loc[held, "y"]
    emb2, cats2 = world["emb"].clone(), world["cats"].copy()
    emb2[torch.from_numpy(held)] = torch.randn(int(held.sum()), emb2.shape[1])
    cats2[held] = np.where(meta2.y[held] == 1, "a", "")
    w2.update(meta=meta2, emb=emb2, cats=cats2)
    b2, _ = tf.run(w2, o)
    assert b1["threshold"] == b2["threshold"] and b1["meta"]["C"] == b2["meta"]["C"]
    for k in ("coef", "intercept", "mean", "scale"):
        assert np.array_equal(b1["binary"][k], b2["binary"][k]) and np.array_equal(b1["category"][k], b2["category"][k])
    assert np.array_equal(b1["global_median"], b2["global_median"])
    assert b1["meta"]["n_train"] == int((world["meta"].fold_burst != 1).sum())


def test_C_is_picked_from_the_grid_and_single_sample_class_ok(world):
    bundle, _ = tf.run(world, opts(C=None))
    assert bundle["meta"]["C"] in tf.CS
    assert bundle["category"]["classes"].count("single") == 1
    h = fit_head(np.random.default_rng(0).normal(size=(6, 4)), np.array(["u"] * 6, dtype=object), 1.0, binary=False)
    assert np.allclose(head_softmax(h, np.zeros((2, 4))), 1.0)
    two = fit_head(np.random.default_rng(1).normal(size=(20, 4)), np.array(["u", "v"] * 10, dtype=object), 1.0, binary=False)
    assert np.allclose(head_softmax(two, np.ones((3, 4))).sum(1), 1) and two["coef"].shape == (2, 4)


def test_head_matches_sklearn():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6)).astype(np.float32)
    y = (X[:, 0] + 0.5 * rng.normal(size=200) > 0).astype(int)
    h = fit_head(X, y, 0.5)
    Z = (X - h["mean"]) / h["scale"]
    ref = LogisticRegression(C=0.5, class_weight="balanced", max_iter=300).fit(Z, y).predict_proba(Z)[:, 1]
    assert np.allclose(head_prob(h, X), ref, atol=1e-6)
    ctx = frame_context(torch.from_numpy(X), np.zeros(200, int), "median")
    assert make_features(torch.from_numpy(X), np.zeros(200, int), "context").shape == (200, 12) and ctx.shape == (200, 6)


REAL = Path(__file__).resolve().parents[1] / "work"


@pytest.mark.skipif(not (REAL / "features/IR/convnext_atto.d2_in1k/info.json").exists(), reason="no extracted features")
def test_consistency_on_real_frames():
    """FrozenClassifier on GT quads of real train frames vs the probabilities of the stored training features."""
    a = Namespace(crops_root=REAL / "crops", features_root=REAL / "features", modality="IR", backbone_tag="convnext_atto.d2_in1k",
                  train_dir=None, category=False)
    d = tf.load_data(a)
    meta = d["meta"]
    if not Path(meta.img_path[0]).exists():
        pytest.skip("train images not available")
    bundle, _ = tf.run(d, opts(modality="IR", category=False))
    try:
        clf = FrozenClassifier(bundle, "cpu", model=build_frozen(d["info"]["backbone"], d["info"]["out_hw"]))
    except Exception as e:  # noqa: BLE001 - pretrained weights not downloadable
        pytest.skip(f"backbone unavailable: {e}")
    worst = 0.0
    for f in meta.frame_id.drop_duplicates().sample(4, random_state=0):
        idx = np.flatnonzero(meta.frame_id == f)
        quads = [json.loads(q) for q in meta.quad[idx]]
        X = make_features(d["emb"][idx], meta.frame_id.to_numpy()[idx], "context")
        worst = max(worst, np.abs(clf.predict(cv2.imread(meta.img_path[idx[0]]), quads)["prob"] - head_prob(bundle["binary"], X)).max())
    print("max |dprob| real frames (cpu fp32 vs fp16-extracted features):", worst)
    assert worst < 0.1

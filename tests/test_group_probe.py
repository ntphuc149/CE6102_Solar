import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import group_probe as gp  # noqa: E402


def make_root(tmp_path, signal=True, seed=0):
    """3 scenes x 12 frames x 6 modules; scene G1 and G2 hold defects. Embedding dim 8: dim 0 = defect signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for gi, g in enumerate(["G0", "G1", "G2"]):
        for f in range(12):
            for m in range(6):
                rows.append({"crop_id": f"{g}_{f}_{m}", "frame_id": f"{g}_{f}", "group": g, "fold_group": gi,
                             "y": int(g != "G0" and m == 0 and f % 2 == 0)})
    meta = pd.DataFrame(rows)
    (tmp_path / "crops" / "IR").mkdir(parents=True)
    meta.to_csv(tmp_path / "crops" / "IR" / "meta.csv", index=False)
    n = len(meta)
    cls = rng.normal(size=(n, 8)).astype(np.float16)
    mean = rng.normal(size=(n, 8)).astype(np.float16)
    if signal:
        cls[:, 0] += 6 * meta.y.to_numpy()
    d = tmp_path / "feat" / "IR" / "tagA"
    d.mkdir(parents=True)
    np.save(d / "cls.npy", cls); np.save(d / "mean.npy", mean); np.save(d / "grid.npy", np.zeros((n, 1, 8), np.float16))
    (d / "info.json").write_text("{}")
    di = tmp_path / "feat" / "IR" / "intensity"
    di.mkdir()
    st = rng.normal(size=(n, 3)).astype(np.float32)
    st[:, 0] += 5 * meta.y.to_numpy()
    np.save(di / "stats.npy", st)
    return meta


def test_parse_spec_defaults_and_errors():
    s = gp.parse_spec("name=a,tags=x+y,feat=global+intensity,C=0.5")
    assert s["name"] == "a" and s["C"] == "0.5" and s["model"] == "lr" and s["tags"] == "x+y"
    try:
        gp.parse_spec("tags=x")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_sample_weights_group_mode_balances_scenes():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])
    g = np.array(["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"])
    w = gp.sample_weights(y, g, "group")
    assert abs(w.mean() - 1) < 1e-9
    assert abs(w[(g == "A") & (y == 1)].sum() - w[(g == "B") & (y == 1)].sum()) < 1e-9     # each defective scene weighs the same
    assert gp.sample_weights(y, g, "class") is None


def test_run_one_finds_signal_and_ensemble(tmp_path):
    make_root(tmp_path)
    store = gp.Store(tmp_path / "crops", tmp_path / "feat", "IR")
    df, oof = gp.run_one(store, gp.parse_spec("name=emb,tags=tagA,feat=global,C=1"), [0, 1, 2])
    assert set(df.fold) == {1, 2}                                 # fold 0 has no defect
    assert (df.AP > 0.85).all() and (df.hit1 > 0.85).all()
    df2, oof2 = gp.run_one(store, gp.parse_spec("name=int,feat=intensity,model=hgb"), [0, 1, 2])
    assert (df2.AUROC > 0.8).all()
    for kind in ("int_raw", "int_diff", "int_z"):
        d3, _ = gp.run_one(store, gp.parse_spec(f"name={kind},feat={kind},C=1"), [1, 2])
        assert len(d3) == 2
    X, n_emb = gp.design(store, gp.parse_spec("name=m,tags=tagA,feat=global+int_diff"))
    assert X.shape[1] == 16 + 3 and n_emb == 16
    ens = gp.run_ensemble(store, "mix", [oof, oof2], [0, 1, 2])
    assert len(ens) == 2 and (ens.AP > 0.7).all()
    assert "emb" in gp.summarize(pd.concat([df, df2, ens]))


def test_pca_group_weights_and_external(tmp_path):
    make_root(tmp_path)
    rng = np.random.default_rng(1)
    d = tmp_path / "feat" / "ext" / "ext1" / "tagA"
    d.mkdir(parents=True)
    n = 40
    y = np.array([1] * 10 + [0] * 30)
    cls = rng.normal(size=(n, 8)).astype(np.float16); cls[:, 0] += 6 * y
    np.save(d / "cls.npy", cls); np.save(d / "mean.npy", rng.normal(size=(n, 8)).astype(np.float16))
    pd.DataFrame({"y": y, "cls": ["Hot"] * 10 + ["Ok"] * 25 + ["Veg"] * 5}).to_csv(d / "labels.csv", index=False)
    store = gp.Store(tmp_path / "crops", tmp_path / "feat", "IR")
    spec = gp.parse_spec("name=e,tags=tagA,feat=global,w=group,pca=14,ext=ext1,extpos=Hot,extneg=Ok,extnegratio=2,extw=0.5")
    Xe, ye = gp.external_rows(store, spec, 0)
    assert ye.sum() == 10 and (ye == 0).sum() == 20 and Xe.shape[1] == 16      # 'Veg' dropped, 2 negatives per positive
    df, _ = gp.run_one(store, spec, [1, 2])
    assert len(df) == 2 and (df.AUROC > 0.8).all()
    bad = gp.parse_spec("name=b,tags=tagA,feat=context,ext=ext1")
    try:
        gp.external_rows(store, bad, 0)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_frame_metrics_rank_policy():
    y = np.array([1, 0, 0, 0, 0, 1, 0, 0])
    s = np.array([0.9, 0.1, 0.2, 0.3, 0.1, 0.8, 0.7, 0.2])
    fr = np.array(["a"] * 4 + ["b"] * 4)
    m = gp.frame_metrics(y, s, fr, prior=1.0)
    assert m["hit1"] == 1.0 and m["pol_cap1"] == 1.0                    # both frames flagged, top-1 each is the defect

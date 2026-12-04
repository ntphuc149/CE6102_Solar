"""Frozen-feature experiments for stage 2 (out-of-fold, no fine-tuning): linear probe, one-class / PatchCore-style
kNN scores on NORMAL crops, per-frame context, and combinations.

    python scripts/feature_experiments.py --modality EO --backbone-tag vit_base_patch14_dinov2.lvd142m --out work/fe_EO.csv
    python scripts/feature_experiments.py --modality IR --backbone-tag ... --scheme fold_group --compare-val-probs run/val_probs.csv

Methods (score: higher = more defective):
  logreg_global      M1  logistic regression on standardised [cls, mean]
  knn_normal_global  M2  mean distance to the k nearest NORMAL train crops (global embedding)
  patch_knn_normal   M3  PatchCore: max over the crop's grid patches of the NN distance to normal train patches
  frame_rel_*        M4  M2/M3 score (log) minus the median of the OTHER crops of the same frame; ctx_dist = embedding
                         distance to the median embedding of the other crops of the frame
  logreg_context     M5  logistic regression on [emb, emb - frame_context(emb)]
  combo_*            M6  logistic regression / gradient boosting on [emb, emb - ctx] and/or the M2-M4 scores
Split: train = crops with scheme-fold != k, val = fold == k (ALL val crops scored). Banks only hold train NORMAL crops;
one-class scores of TRAIN crops (inputs of M6) exclude the crop's own burst from the bank. The regularisation C is chosen
on a burst-grouped split inside the training folds. Frame context only uses crops of the same frame (a frame lies
inside one fold in every scheme); single-crop frames fall back to the global median (see features.frame_context).
Outputs: --out (results csv: fold / pooled / group rows), *_oof.csv (per-crop out-of-fold scores), *_corr.csv.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pvdet.features import (auroc_ap_f1, frame_context, knn_score, load_features, normalize,  # noqa: E402
                            patch_knn_score, subsample_bank)

SCHEMES = ("fold_frame", "fold_burst", "fold_group")
CS = (0.01, 0.1, 1.0)


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops-root", default="work/crops")
    ap.add_argument("--features-root", default="work/features")
    ap.add_argument("--modality", required=True, choices=("EO", "IR"))
    ap.add_argument("--backbone-tag", required=True)
    ap.add_argument("--scheme", default="fold_burst", choices=SCHEMES)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--bank-size", type=int, default=20000)
    ap.add_argument("--patch-bank-size", type=int, default=60000)
    ap.add_argument("--k", type=int, default=5, help="neighbours for the global kNN score")
    ap.add_argument("--patch-k", type=int, default=1)
    ap.add_argument("--topk-patches", type=int, default=1, help="1 = max over patches")
    ap.add_argument("--combo-max-train", type=int, default=12000, help="max train crops (whole frames) for the M6 stacker")
    ap.add_argument("--device", default=None, help="cuda index or 'cpu' (default: cuda if available)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="work/feature_results.csv")
    ap.add_argument("--compare-val-probs", help="val_probs.csv (crop_id,y,prob) of the fine-tuned classifier")
    return ap.parse_args()


# ---------------------------------------------------------------- data
def load_data(a) -> dict:
    meta = pd.read_csv(Path(a.crops_root) / a.modality / "meta.csv")
    f = load_features(a.features_root, a.modality, a.backbone_tag)
    if "rows" in f:
        meta = meta.iloc[f["rows"]].reset_index(drop=True)
    assert len(meta) == len(f["cls"]), "features and meta.csv differ in length"
    return make_data(meta, f["cls"], f["mean"], f["grid"])


def make_data(meta: pd.DataFrame, cls, mean, grid) -> dict:
    raw = torch.cat([torch.as_tensor(np.array(cls)).float(), torch.as_tensor(np.array(mean)).float()], 1)
    emb = normalize(torch.cat([normalize(cls), normalize(mean)], 1))         # global embedding, unit norm
    return {"meta": meta.reset_index(drop=True), "raw": raw, "emb": emb, "grid": grid}


def check_no_leak(meta: pd.DataFrame, scheme: str, k: int, train_idx, val_idx, bank_idx=(), lab_idx=()) -> None:
    """Assert that nothing derived from fold k reaches training: label users and bank members come from the train folds,
    banks contain normals only."""
    fold = meta[scheme].to_numpy()
    assert not np.intersect1d(train_idx, val_idx).size and (fold[train_idx] != k).all() and (fold[val_idx] == k).all()
    for name, idx in (("bank", bank_idx), ("labelled", lab_idx)):
        assert (fold[np.asarray(idx, int)] != k).all(), f"held-out crop used in {name}"
    assert (meta["y"].to_numpy()[np.asarray(bank_idx, int)] == 0).all(), "bank holds a defect crop"


# ---------------------------------------------------------------- models
def inner_split(y, bursts, seed=0, frac=0.25):
    """Boolean inner-validation mask, whole bursts; both classes on both sides or None."""
    rng = np.random.default_rng(seed)
    pos_b = np.unique(bursts[y == 1])
    neg_b = np.setdiff1d(np.unique(bursts), pos_b)
    if len(pos_b) < 2:
        return None
    take = lambda b: rng.choice(b, max(1, round(frac * len(b))), replace=False) if len(b) else b  # noqa: E731
    m = np.isin(bursts, np.concatenate([take(pos_b), take(neg_b)]))
    return m if y[m].min() != y[m].max() and y[~m].min() != y[~m].max() else None


def fit_logreg(X, y, bursts, seed=0, Cs=CS):
    """Standardise + class-balanced logistic regression; C picked by AP on a burst-grouped split of the TRAIN data.
    Returns (predict_fn, chosen C)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score

    def fit(Xa, ya, C):
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=300).fit((Xa - mu) / sd, ya)
        return lambda Z: lr.decision_function((Z - mu) / sd)

    X = np.asarray(X, dtype=np.float32)
    m = inner_split(y, bursts, seed)
    C = 0.1
    if m is not None:
        aps = [average_precision_score(y[m], fit(X[~m], y[~m], c)(X[m])) for c in Cs]
        C = Cs[int(np.argmax(aps))]
    return fit(X, y, C), C


def fit_gbt(X, y, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    w = np.where(y == 1, (y == 0).sum() / max(1, (y == 1).sum()), 1.0)
    m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=seed)
    m.fit(X, y, sample_weight=w)
    return lambda Z: m.decision_function(Z)


def one_class_scores(a, d, query_idx, bank_idx, patch_bank, exclude_burst: bool, dev) -> dict:
    """M2 and M3 raw scores of the crops `query_idx`; with exclude_burst the bank members of the query's own burst are
    ignored (leak-free scores for TRAIN crops)."""
    meta = d["meta"]
    burst = meta["burst_id"].to_numpy()
    qi = burst[query_idx] if exclude_burst else None
    s2 = knn_score(d["emb"][query_idx], d["emb"][bank_idx], a.k, device=dev, query_ids=qi,
                   bank_ids=burst[bank_idx] if exclude_burst else None)
    pb, pb_ids = patch_bank
    s3 = patch_knn_score(_take(d["grid"], query_idx), pb, a.patch_k,
                         a.topk_patches, device=dev, query_ids=qi, bank_ids=pb_ids if exclude_burst else None)
    return {"knn": s2, "patch": s3}


def _take(arr, idx):
    """arr[idx] for numpy / memmap (sorted read, original order restored)."""
    idx = np.asarray(idx)
    order = np.argsort(idx)
    out = np.empty((len(idx),) + arr.shape[1:], arr.dtype)
    out[order] = arr[idx[order]]
    return out


def make_patch_bank(a, d, normal_idx, rng):
    """(patches (M, D) float, burst id per patch) sampled from the grids of `normal_idx` crops."""
    g = d["grid"]
    p = g.shape[1]
    m = min(a.patch_bank_size, len(normal_idx) * p)
    flat = np.sort(rng.choice(len(normal_idx) * p, m, replace=False))
    crops, cells = normal_idx[flat // p], flat % p
    order = np.argsort(crops, kind="stable")
    out = np.empty((m, g.shape[2]), g.dtype)
    out[order] = g[crops[order], cells[order]]
    return torch.from_numpy(out), d["meta"]["burst_id"].to_numpy()[crops]


def relative(score, frames, log=True):
    s = np.log(np.maximum(score, 1e-6)) if log else score
    return s - frame_context(torch.as_tensor(s, dtype=torch.float32), frames, "median").numpy()


def ctx_dist(emb, frames):
    ctx = normalize(frame_context(emb, frames, "median"))
    return (1.0 - (emb * ctx).sum(1)).numpy()


def score_feats(sc, emb, frames):
    """Per-crop score features (names -> arrays) from the one-class scores and embeddings of one split."""
    f = {"knn": sc["knn"], "patch": sc["patch"], "knn_rel": relative(sc["knn"], frames),
         "patch_rel": relative(sc["patch"], frames), "ctx_dist": ctx_dist(emb, frames)}
    return f


def pick_train_frames(meta, tr, max_crops, rng):
    """Subset of train crops made of whole frames (all positive frames kept) with <= ~max_crops crops."""
    if len(tr) <= max_crops:
        return tr
    sub = meta.iloc[tr]
    pos_f = set(sub[sub.y == 1].frame_id)
    others = [f for f in rng.permutation(sub.frame_id.unique()) if f not in pos_f]
    keep, n = set(pos_f), int(sub.frame_id.isin(pos_f).sum())
    for f in others:
        if n >= max_crops:
            break
        keep.add(f)
        n += int((sub.frame_id == f).sum())
    return tr[sub.frame_id.isin(keep).to_numpy()]


# ---------------------------------------------------------------- one fold
def run_fold(a, d, k: int, dev=None) -> dict:
    """Scores of every method for the val crops of fold k. Returns {'val': row indices, method: scores}."""
    meta = d["meta"]
    y, burst, frame = meta["y"].to_numpy(), meta["burst_id"].to_numpy(), meta["frame_id"].to_numpy()
    fold = meta[a.scheme].to_numpy()
    tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    rng = np.random.default_rng([a.seed, k])
    normals = tr[y[tr] == 0]
    bank_idx = normals[subsample_bank(np.arange(len(normals)), a.bank_size, a.seed + k, return_idx=True)[0]]
    patch_bank = make_patch_bank(a, d, normals, rng)
    check_no_leak(meta, a.scheme, k, tr, va, bank_idx=bank_idx, lab_idx=tr)
    out, emb = {"val": va}, d["emb"]

    # M1: linear probe on the raw standardised [cls, mean]
    f, c = fit_logreg(d["raw"][tr].numpy(), y[tr], burst[tr], a.seed)
    out["logreg_global"] = f(d["raw"][va].numpy())
    # M2 / M3 / M4 on the held-out crops
    sc = one_class_scores(a, d, va, bank_idx, patch_bank, False, dev)
    out["knn_normal_global"], out["patch_knn_normal"] = sc["knn"], sc["patch"]
    sv = score_feats(sc, emb[va], frame[va])
    out["frame_rel_knn"], out["frame_rel_patch"], out["ctx_dist"] = sv["knn_rel"], sv["patch_rel"], sv["ctx_dist"]
    # M5: [emb, emb - frame context]; context only from the crops of the same frame inside each split
    def ctx_feat(idx):
        return torch.cat([emb[idx], emb[idx] - frame_context(emb[idx], frame[idx], "median")], 1).numpy()
    f5, c5 = fit_logreg(ctx_feat(tr), y[tr], burst[tr], a.seed)
    out["logreg_context"] = f5(ctx_feat(va))
    # M6: stack on leak-free train scores (own burst excluded from the bank) of a whole-frame train subset
    ts = pick_train_frames(meta, tr, a.combo_max_train, rng)
    sct = one_class_scores(a, d, ts, bank_idx, patch_bank, True, dev)
    st = score_feats(sct, emb[ts], frame[ts])
    names = list(st)
    S_tr, S_va = np.stack([st[n] for n in names], 1), np.stack([sv[n] for n in names], 1)
    S_tr, S_va = np.concatenate([S_tr, np.log(np.maximum(S_tr[:, :2], 1e-6))], 1), np.concatenate(
        [S_va, np.log(np.maximum(S_va[:, :2], 1e-6))], 1)
    check_no_leak(meta, a.scheme, k, tr, va, bank_idx=bank_idx, lab_idx=ts)
    fs, _ = fit_logreg(S_tr, y[ts], burst[ts], a.seed)
    out["combo_scores_lr"] = fs(S_va)
    if y[ts].min() != y[ts].max():
        out["combo_scores_gbt"] = fit_gbt(S_tr, y[ts], a.seed)(S_va)
        ff, _ = fit_logreg(np.concatenate([ctx_feat(ts), S_tr], 1), y[ts], burst[ts], a.seed)
        out["combo_full_lr"] = ff(np.concatenate([ctx_feat(va), S_va], 1))
    out["_C"] = {"logreg_global": c, "logreg_context": c5}
    return out


# ---------------------------------------------------------------- reporting
def summarize(meta: pd.DataFrame, oof: pd.DataFrame, methods) -> pd.DataFrame:
    """Rows: fold / pooled / group metrics for every method; `oof` has crop rows with fold, y, group, scores."""
    rows = []
    for m in methods:
        for k, g in list(oof.groupby("fold")) + [("pooled", oof)]:
            rows.append({"scope": "fold" if k != "pooled" else "pooled", "fold": k, "group": "all", "method": m,
                         **auroc_ap_f1(g["y"], g[m])})
        for gr in sorted(oof.loc[oof.y == 1, "group"].unique()):
            g = oof[oof.group == gr]
            rows.append({"scope": "group", "fold": "pooled", "group": gr, "method": m, **auroc_ap_f1(g["y"], g[m])})
    return pd.DataFrame(rows)


def compare_val_probs(oof: pd.DataFrame, path: str, methods) -> pd.DataFrame:
    vp = pd.read_csv(path)
    j = oof.merge(vp[["crop_id", "prob"]], on="crop_id")
    rows = []
    for m in methods:
        rows.append({"method": m, "n": len(j), "spearman_vs_prob": j[m].rank().corr(j["prob"].rank()),
                     **{f"{k}_method": v for k, v in auroc_ap_f1(j.y, j[m]).items() if k in ("auroc", "ap")},
                     **{f"{k}_prob": v for k, v in auroc_ap_f1(j.y, j["prob"]).items() if k in ("auroc", "ap")}})
    return pd.DataFrame(rows)


def run(a, d=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = d or load_data(a)
    meta, parts, t0 = d["meta"], [], time.time()
    print(f"{a.modality} {a.backbone_tag}: {len(meta)} crops, {int(meta.y.sum())} positives, D={d['emb'].shape[1]}, "
          f"grid {tuple(d['grid'].shape[1:])}; scheme {a.scheme}", flush=True)
    for k in a.folds:
        t1 = time.time()
        r = run_fold(a, d, k, a.device)
        va = r["val"]
        df = meta.iloc[va][["crop_id", "frame_id", "group", "y"]].copy()
        df["fold"] = k
        for m, s in r.items():
            if m not in ("val", "_C"):
                df[m] = s
        parts.append(df)
        print(f"fold {k}: {len(va)} val crops ({int(df.y.sum())} pos), C {r['_C']}, {time.time() - t1:.0f}s", flush=True)
    oof = pd.concat(parts, ignore_index=True)
    methods = [m for m in oof.columns if m not in ("crop_id", "frame_id", "group", "y", "fold")]
    return summarize(meta, oof, methods), oof


def main() -> None:
    a = parse()
    res, oof = run(a)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    oof.to_csv(out.with_name(out.stem + "_oof.csv"), index=False)
    methods = list(res.method.unique())
    pd.set_option("display.width", 200)
    pool = res[res.scope == "pooled"].set_index("method")[["n_pos", "auroc", "ap", "f1", "rec_p50"]]
    print("\nPOOLED out-of-fold\n", pool.round(4).to_string())
    fa = res[res.scope == "fold"].pivot(index="method", columns="fold", values="ap").reindex(methods)
    print("\nAP per fold\n", fa.round(3).to_string())
    ga = res[res.scope == "group"].pivot(index="method", columns="group", values="ap").reindex(methods)
    print("\nAP per group (pooled OOF)\n", ga.round(3).to_string())
    if a.compare_val_probs:
        cm = compare_val_probs(oof, a.compare_val_probs, methods)
        cm.to_csv(out.with_name(out.stem + "_corr.csv"), index=False)
        print("\nvs fine-tuned classifier val_probs\n", cm.round(4).to_string(index=False))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()

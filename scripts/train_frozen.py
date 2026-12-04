"""Train the frozen-feature module classifier (pvdet.frozen.FrozenClassifier) from extracted features.

    # submission model: every crop
    python scripts/train_frozen.py --modality EO --backbone-tag vit_large_patch14_dinov2.lvd142m --train-dir DIR \
        --scheme full --features context --cv --out work/models/frozen_EO_full.joblib
    # validation model: folds != 0 (use with eval_system), plus out-of-fold probabilities of every fold
    python scripts/train_frozen.py --modality IR --backbone-tag ... --train-dir DIR --scheme fold_burst --fold 0 --cv

Features come from scripts/extract_features.py (cls.npy, mean.npy, info.json; rows.npy for subset extractions). Binary
model: standardised [emb] ('global') or [emb, emb - frame context] ('context') -> class-balanced logistic regression; C from
{0.01, 0.1, 1} on a burst-grouped split INSIDE the training crops. Category model (optional): multinomial logistic regression
on the defective crops only, proxy categories of scripts/text_analysis.category (reasons read from the labelme JSONs).
Frame context of the training crops uses every GT module of the frame, as the detector boxes at inference.
No-leak rules: the scaler, regression, C and threshold only see crops outside the held-out fold. The threshold maximises F1
on out-of-fold probabilities: with --scheme full on the OOF of every fold of --cv-scheme; for a fold model on a NESTED OOF
over the remaining folds only (so the held-out fold never influences it). Without --cv the threshold is 0.5.
--cv writes crop_id,y,group,fold,prob[,cat_true,p_<category>...] for all folds of the scheme (--cv-scheme if --scheme full).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pvdet.features import auroc_ap_f1, load_features  # noqa: E402
from pvdet.frozen import (FEATURES, build_frozen, embed_cls_mean, fit_head, head_prob, head_softmax,  # noqa: E402
                          make_bundle, make_features, save_frozen)
from feature_experiments import CS, inner_split  # noqa: E402
from text_analysis import category  # noqa: E402

SCHEMES = ("full", "fold_frame", "fold_burst", "fold_group")


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops-root", default="work/crops")
    ap.add_argument("--features-root", default="work/features")
    ap.add_argument("--modality", required=True, choices=("EO", "IR"))
    ap.add_argument("--backbone-tag", required=True)
    ap.add_argument("--train-dir", help="train dir with {EO,IR}/label/*.json (category reasons); needed with --category")
    ap.add_argument("--scheme", default="full", choices=SCHEMES)
    ap.add_argument("--fold", type=int, default=0, help="held-out fold of --scheme (ignored with --scheme full)")
    ap.add_argument("--features", default="context", choices=FEATURES)
    ap.add_argument("--C", type=float, help="fix the binary regularisation (default: pick from 0.01 / 0.1 / 1 on an inner split)")
    ap.add_argument("--class-weight", default="balanced", choices=("balanced", "none"))
    ap.add_argument("--category", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cat-C", type=float, default=1.0)
    ap.add_argument("--cv", action="store_true", help="out-of-fold probabilities of all folds + F1-optimal threshold")
    ap.add_argument("--cv-scheme", default="fold_burst", choices=SCHEMES[1:], help="folds used by --cv with --scheme full")
    ap.add_argument("--save-backbone", action="store_true", help="embed the backbone weights in the model file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="model file (default work/models/frozen_{MOD}_{tag}_{scheme}[{fold}]_{features}.joblib)")
    return ap.parse_args()


# ---------------------------------------------------------------- data
def read_categories(meta: pd.DataFrame, train_dir, modality: str) -> np.ndarray:
    """Proxy category of every defective crop ('' for the others), reasons from the train labelme JSONs."""
    out, cache = np.full(len(meta), "", dtype=object), {}
    for i, r in enumerate(meta.itertuples()):
        if r.y != 1:
            continue
        if r.frame_id not in cache:
            cache[r.frame_id] = json.loads((Path(train_dir) / modality / "label" / f"{r.frame_id}.json")
                                           .read_text("utf-8"))["shapes"]
        out[i] = category(modality, r.group, cache[r.frame_id][int(r.shape_idx)]["reason"])
    return out


def load_data(a) -> dict:
    meta = pd.read_csv(Path(a.crops_root) / a.modality / "meta.csv")
    f = load_features(a.features_root, a.modality, a.backbone_tag, mmap=False)
    if "rows" in f:
        meta = meta.iloc[f["rows"]].reset_index(drop=True)
    assert len(meta) == len(f["cls"]), "features and meta.csv differ in length"
    emb = embed_cls_mean(torch.as_tensor(f["cls"]).float(), torch.as_tensor(f["mean"]).float())
    cats = read_categories(meta, a.train_dir, a.modality) if a.category else np.full(len(meta), "", dtype=object)
    return {"meta": meta, "emb": emb, "cats": cats, "info": f["info"]}


# ---------------------------------------------------------------- fitting
def design(d: dict, idx: np.ndarray, features: str) -> np.ndarray:
    """Design matrix of the crops idx; frame context only uses crops of idx (frames never straddle folds)."""
    return make_features(d["emb"][idx], d["meta"]["frame_id"].to_numpy()[idx], features)


def pick_C(X, y, bursts, o) -> float:
    """C by AP on a burst-grouped split of the training crops only (as feature_experiments.fit_logreg)."""
    from sklearn.metrics import average_precision_score
    m = inner_split(y, bursts, o.seed)
    if m is None:
        return 0.1
    aps = [average_precision_score(y[m], head_prob(fit_head(X[~m], y[~m], c, o.cw), X[m])) for c in CS]
    return CS[int(np.argmax(aps))]


def fit_on(d: dict, idx: np.ndarray, o, C: float | None = None) -> dict:
    """Binary (+ category) heads and the global median embedding from the crops idx only."""
    meta, y = d["meta"], d["meta"]["y"].to_numpy()[idx]
    X = design(d, idx, o.features)
    C = C or o.C or pick_C(X, y, meta["burst_id"].to_numpy()[idx], o)
    out = {"binary": fit_head(X, y, C, o.cw), "category": None, "C": C,
           "global_median": d["emb"][idx].median(0).values.numpy()}
    pos = y == 1
    if o.category and pos.any():
        out["category"] = fit_head(X[pos], d["cats"][idx][pos], o.cat_C, "balanced", 3000, binary=False)
    return out


def predict_on(d: dict, parts: dict, idx: np.ndarray, o) -> tuple[np.ndarray, np.ndarray | None]:
    X = design(d, idx, o.features)
    return head_prob(parts["binary"], X), head_softmax(parts["category"], X) if parts["category"] else None


def oof(d: dict, idx: np.ndarray, col: str, o, C: float | None = None, cat_names: list | None = None) -> dict:
    """Out-of-fold probabilities of the crops idx: for every fold k of `col` (within idx) train on idx minus fold k.
    Returns arrays aligned with idx: prob (NaN where a fold could not be trained), cat_probs (n, len(cat_names))."""
    fold = d["meta"][col].to_numpy()
    y = d["meta"]["y"].to_numpy()
    prob = np.full(len(idx), np.nan)
    cp = np.full((len(idx), len(cat_names or [])), np.nan)
    for k in sorted(set(fold[idx])):
        va = fold[idx] == k
        tr, te = idx[~va], idx[va]
        assert not np.intersect1d(tr, te).size and (fold[tr] != k).all(), "held-out crop used for training"
        if len(set(y[tr])) < 2:
            continue
        parts = fit_on(d, tr, o, C)
        p, c = predict_on(d, parts, te, o)
        prob[va] = p
        if c is not None and cat_names:
            cols = [cat_names.index(n) for n in parts["category"]["classes"]]
            cp[np.ix_(va, range(len(cat_names)))] = 0.0       # classes unseen in this fold's training data
            cp[np.ix_(va, cols)] = c
    return {"prob": prob, "cat_probs": cp}


def best_f1_threshold(y, p) -> float:
    from sklearn.metrics import precision_recall_curve
    ok = ~np.isnan(p)
    y, p = np.asarray(y)[ok], p[ok]
    if len(y) == 0 or y.min() == y.max():
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


# ---------------------------------------------------------------- one run
def run(d: dict, o) -> tuple[dict, pd.DataFrame | None]:
    """Train per the namespace `o` (scheme, fold, features, C, cw, category, cat_C, cv, cv_scheme, seed, save_backbone,
    modality). Returns (bundle for pvdet.frozen.save_frozen, out-of-fold dataframe or None)."""
    meta = d["meta"]
    y, allidx = meta["y"].to_numpy(), np.arange(len(meta))
    col = o.cv_scheme if o.scheme == "full" else o.scheme
    if o.scheme == "full":
        idx = allidx
    else:
        idx = np.flatnonzero(meta[o.scheme].to_numpy() != o.fold)
        assert (meta[o.scheme].to_numpy()[idx] != o.fold).all()
    t0 = time.time()
    parts = fit_on(d, idx, o)
    C, thr, thr_src, df = parts["C"], 0.5, "default", None
    if o.cv:
        cat_names = sorted({c for c in d["cats"] if c}) if o.category else []
        res = oof(d, allidx, col, o, cat_names=cat_names)
        df = meta[["crop_id", "y", "group"]].copy()
        df["fold"] = meta[col].to_numpy()
        df["prob"] = res["prob"]
        if cat_names:
            df["cat_true"] = d["cats"]
            for j, n in enumerate(cat_names):
                df[f"p_{n}"] = res["cat_probs"][:, j]
        if o.scheme == "full":
            thr, thr_src = best_f1_threshold(y, res["prob"]), f"oof_all_folds_{col}"
        else:                                                  # nested: fold k never reaches the threshold
            inner = oof(d, idx, col, o, C=C)
            thr, thr_src = best_f1_threshold(y[idx], inner["prob"]), f"nested_oof_excluding_{col}_{o.fold}"
    pos = y[idx] == 1
    cnt = pd.Series(d["cats"][idx][pos]).value_counts().to_dict() if o.category else {}
    info = d["info"]
    sd = None
    if o.save_backbone:
        sd = build_frozen(info["backbone"], info["out_hw"], d["info"].get("pretrained", True)).state_dict()
    bundle = make_bundle(
        o.modality, info, o.features, parts["global_median"], parts["binary"], parts["category"], thr,
        {"scheme": o.scheme, "fold": None if o.scheme == "full" else int(o.fold), "cv_scheme": col if o.cv else None,
         "C": C, "cat_C": o.cat_C if parts["category"] else None, "class_weight": o.cw, "seed": o.seed,
         "n_train": int(len(idx)), "n_pos": int(pos.sum()), "n_total_rows": int(len(meta)),
         "category_counts": cnt, "threshold_source": thr_src, "backbone_tag": d["info"].get("tag"),
         "extraction_fraction": d["info"].get("fraction"), "train_seconds": round(time.time() - t0, 1)}, sd)
    return bundle, df


def summarize(df: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    ok = df.dropna(subset=["prob"])
    print("pooled OOF:", {k: round(v, 4) if isinstance(v, float) else v for k, v in auroc_ap_f1(ok.y, ok.prob).items()})
    rows = [{"fold": k, **{m: v for m, v in auroc_ap_f1(g.y, g.prob).items() if m in ("n", "n_pos", "ap", "auroc")}}
            for k, g in ok.groupby("fold")]
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    pc = [c for c in df.columns if c.startswith("p_")]
    pos = df[(df.y == 1) & df[pc].notna().all(axis=1)] if pc else df.iloc[:0]
    if len(pos):
        pred = np.array([c[2:] for c in pc], dtype=object)[pos[pc].to_numpy().argmax(1)]
        print(f"category OOF accuracy on {len(pos)} defective crops: {float((pred == pos.cat_true.to_numpy()).mean()):.3f}")


def main() -> None:
    a = parse()
    if a.category and not a.train_dir:
        sys.exit("--train-dir is required with --category (use --no-category to skip the category model)")
    a.cw = None if a.class_weight == "none" else a.class_weight
    d = load_data(a)
    meta = d["meta"]
    print(f"{a.modality} {a.backbone_tag}: {len(meta)} crops, {int(meta.y.sum())} positives, scheme {a.scheme}"
          f"{'' if a.scheme == 'full' else f' fold {a.fold}'}, features {a.features}", flush=True)
    bundle, df = run(d, a)
    tag = f"{a.scheme}{'' if a.scheme == 'full' else a.fold}"
    out = Path(a.out or f"work/models/frozen_{a.modality}_{a.backbone_tag}_{tag}_{a.features}.joblib")
    save_frozen(bundle, out)
    m = bundle["meta"]
    print(f"saved {out}: C {m['C']}, threshold {bundle['threshold']:.4f} ({m['threshold_source']}), "
          f"categories {m['category_counts'] or 'none'}")
    if df is not None:
        p = out.with_suffix(".oof.csv")
        df.to_csv(p, index=False)
        print(f"saved {p}")
        summarize(df)


if __name__ == "__main__":
    main()

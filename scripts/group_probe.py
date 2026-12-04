"""Leave-scene-out probe of frozen features (the cheap, comparable test bed for stage-2 ideas).

For every fold of `fold_group` that holds defective crops, train a logistic regression (or gradient boosting) on the OTHER
scenes and score the held-out scenes; report AP / AUROC and rank-based policy metrics. Everything is CPU-only given
extracted features (scripts/extract_features.py, scripts/intensity_features.py, scripts/extract_external.py).

    python scripts/group_probe.py --modality IR --crops-root work/crops --features-root work/features --out probe.csv \
        --run "name=dinoL,tags=vit_large_patch14_dinov2.lvd142m,feat=global,C=0.1" \
        --run "name=ctx,tags=vit_large_patch14_dinov2.lvd142m,feat=context,C=0.1" \
        --run "name=int,feat=intensity,model=hgb" --ens "mix=dinoL+int"

A run is comma-separated key=value pairs:
  name      label of the run (no '+' or ',')
  tags      one or more backbone tags joined by '+' (embeddings are concatenated); needed by feat global/context
  feat      parts joined by '+': global | context | intensity (all) | int_raw | int_diff | int_z (low-dimensional statistics:
            raw value / value minus the median of the OTHER modules of the frame / that difference over the frame MAD)
  model     lr (logistic, default) | hgb (histogram gradient boosting)
  C         inverse regularisation of the logistic regression (default 0.1)
  w         class (class-balanced, default) | group (class AND scene balanced: every scene weighs the same)
  pca       reduce the embedding block to this many components (fit on the training scenes; 0 = off)
  ext       external feature set under {features-root}/ext/NAME/{tag} (cls.npy, mean.npy, labels.csv with y,cls)
  extpos    external classes treated as positive, joined by '|' (default: every class with y=1)
  extneg    external classes treated as negative, joined by '|' (default: every class with y=0); other classes are dropped
  extnegratio  at most this many external negatives per external positive (default 10; 0 = no external negatives)
  extw      weight multiplier of the external rows (default 1)
--ens "name=a+b" rank-averages the held-out scores of earlier runs (percentile rank inside each held-out fold).

Metrics per held-out fold (frames = images): AP and AUROC over modules; hit1 / hit2 = share of frames with a defect whose
top-1 / top-2 module is defective; frame_auroc = max module score vs "frame has a defect"; pol_cap1 / pol_cap2 = module F1
of the rank policy "flag the frames whose best score is in the top `prior` share of frames (prior = share of defective
frames in the training scenes), then the top-k modules there" with oracle boxes. These do not need a threshold.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pvdet.features import frame_context, load_features  # noqa: E402
from pvdet.frozen import embed_cls_mean  # noqa: E402

DEFAULTS = {"model": "lr", "C": "0.1", "w": "class", "pca": "0", "extnegratio": "10", "extw": "1", "feat": "global"}


def parse_spec(s: str) -> dict:
    spec = dict(DEFAULTS)
    for kv in s.split(","):
        if kv.strip():
            k, _, v = kv.partition("=")
            spec[k.strip()] = v.strip()
    if "name" not in spec:
        raise ValueError(f"run spec needs name=: {s!r}")
    return spec


# ---------------------------------------------------------------- data
def load_meta(crops_root, modality: str) -> pd.DataFrame:
    return pd.read_csv(Path(crops_root) / modality / "meta.csv")


def load_embedding(features_root, modality: str, tag: str, n_meta: int) -> np.ndarray:
    f = load_features(features_root, modality, tag, mmap=False)
    if "rows" in f:
        raise ValueError(f"{tag}: subset extraction (rows.npy) is not supported by group_probe")
    if len(f["cls"]) != n_meta:
        raise ValueError(f"{tag}: {len(f['cls'])} feature rows but meta has {n_meta}")
    return embed_cls_mean(torch.as_tensor(f["cls"]).float(), torch.as_tensor(f["mean"]).float()).numpy()


def load_intensity(features_root, modality: str, n_meta: int) -> np.ndarray:
    p = Path(features_root) / modality / "intensity" / "stats.npy"
    x = np.load(p).astype(np.float32)
    if len(x) != n_meta:
        raise ValueError(f"intensity stats: {len(x)} rows but meta has {n_meta}")
    return x


def load_external(features_root, name: str, tag: str) -> tuple[np.ndarray, pd.DataFrame]:
    base = Path(features_root) / "ext" / name
    d = base / tag
    if not d.exists() and "_deg" in tag:                        # the external images are already low resolution
        d = base / tag.split("_deg")[0]
    f = load_features_cm(d)
    return embed_cls_mean(torch.as_tensor(f[0]).float(), torch.as_tensor(f[1]).float()).numpy(), pd.read_csv(d / "labels.csv")


def load_features_cm(d: Path):
    return np.load(d / "cls.npy"), np.load(d / "mean.npy")


def intensity_design(raw: np.ndarray, frame_ids) -> np.ndarray:
    """[raw stats, raw - frame median of the OTHER modules, that difference / frame MAD]: scene-normalised, low-dimensional."""
    t = torch.as_tensor(raw)
    ctx = frame_context(t, np.asarray(frame_ids), "median", exclude_self=True).numpy()
    diff = raw - ctx
    s = pd.DataFrame(np.abs(diff)).groupby(np.asarray(frame_ids)).transform("median").to_numpy()
    return np.concatenate([raw, diff, diff / (s + 1e-3)], 1).astype(np.float32)


class Store:
    """Everything the runs need, loaded lazily and cached."""

    def __init__(self, crops_root, features_root, modality: str):
        self.root, self.modality = features_root, modality
        self.meta = load_meta(crops_root, modality)
        self.frames = self.meta["frame_id"].to_numpy()
        self.y = self.meta["y"].to_numpy().astype(int)
        self.group = self.meta["group"].to_numpy()
        self.fold = self.meta["fold_group"].to_numpy()
        self._emb, self._int = {}, None

    def emb(self, tags: str) -> np.ndarray:
        parts = []
        for t in tags.split("+"):
            if t not in self._emb:
                self._emb[t] = load_embedding(self.root, self.modality, t, len(self.meta))
            parts.append(self._emb[t])
        return np.concatenate(parts, 1) if len(parts) > 1 else parts[0]

    def intensity(self, kind: str = "all") -> np.ndarray:
        if self._int is None:
            raw = load_intensity(self.root, self.modality, len(self.meta))
            self._int = (raw.shape[1], intensity_design(raw, self.frames))
        f, d = self._int
        return {"all": d, "raw": d[:, :f], "diff": d[:, f:2 * f], "z": d[:, 2 * f:]}[kind]


def design(store: Store, spec: dict) -> tuple[np.ndarray, int]:
    """Design matrix of ALL crops for the run and the number of leading columns that form the embedding block (for PCA)."""
    blocks, emb_cols = [], 0
    for part in spec["feat"].split("+"):
        if part in ("global", "context"):
            if "tags" not in spec:
                raise ValueError(f"{spec['name']}: feat={part} needs tags=")
            e = store.emb(spec["tags"])
            if part == "context":
                e = np.concatenate([e, e - frame_context(torch.as_tensor(e), store.frames, "median", True).numpy()], 1)
            blocks.append(e)
            emb_cols += e.shape[1]
        elif part == "intensity" or part.startswith("int_"):
            blocks.append(store.intensity("all" if part == "intensity" else part[4:]))
        else:
            raise ValueError(f"unknown feature part {part!r}")
    # the embedding block must come first so that PCA can address it: reorder
    order = sorted(range(len(blocks)), key=lambda i: spec["feat"].split("+")[i].startswith("int"))
    return np.concatenate([blocks[i] for i in order], 1).astype(np.float32), emb_cols


# ---------------------------------------------------------------- fitting
def sample_weights(y: np.ndarray, groups: np.ndarray, mode: str, extra: np.ndarray | None = None) -> np.ndarray | None:
    """None for 'class' (the logistic regression balances by itself); for 'group' every (scene, class) cell gets the same
    total weight so that no scene dominates, normalised to mean 1. `groups` of external rows are 'EXT'."""
    if mode != "group":
        return None
    w = np.zeros(len(y))
    pos_groups = sorted({g for g, yy in zip(groups, y) if yy == 1})
    all_groups = sorted(set(groups))
    for g in all_groups:
        m = groups == g
        n1, n0 = int((m & (y == 1)).sum()), int((m & (y == 0)).sum())
        if n1:
            w[m & (y == 1)] = 0.5 / (len(pos_groups) * n1)
        if n0:
            w[m & (y == 0)] = 0.5 / (len(all_groups) * n0)
    w = w / w.mean()
    if extra is not None:
        w = w * extra
    return w


def fit_predict(Xtr, ytr, Xte, spec: dict, sw=None, n_emb: int = 0) -> np.ndarray:
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    k = int(spec["pca"])
    if k and n_emb:
        from sklearn.decomposition import PCA
        p = PCA(n_components=min(k, n_emb), random_state=0).fit(Ztr[:, :n_emb])
        Ztr = np.concatenate([p.transform(Ztr[:, :n_emb]), Ztr[:, n_emb:]], 1)
        Zte = np.concatenate([p.transform(Zte[:, :n_emb]), Zte[:, n_emb:]], 1)
    if spec["model"] == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        w = sw if sw is not None else np.where(ytr == 1, (ytr == 0).sum() / max(1, (ytr == 1).sum()), 1.0)
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                           random_state=0).fit(Ztr, ytr, sample_weight=w)
        return m.predict_proba(Zte)[:, 1]
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=float(spec["C"]), class_weight="balanced" if sw is None else None, max_iter=300)
    m.fit(Ztr, ytr, sample_weight=sw)
    return m.decision_function(Zte)


# ---------------------------------------------------------------- metrics
def _ap_auroc(y, s) -> tuple[float, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    if y.min() == y.max():
        return float("nan"), float("nan")
    return float(average_precision_score(y, s)), float(roc_auc_score(y, s))


def frame_metrics(y, s, frames, prior: float) -> dict:
    df = pd.DataFrame({"y": y, "s": s, "f": frames})
    pos_frames = df.groupby("f").y.max()
    hit1, hit2, best = [], [], {}
    for f, g in df.groupby("f"):
        top = g.sort_values("s", ascending=False)
        best[f] = top.s.iloc[0]
        if pos_frames[f] == 1:
            hit1.append(top.y.iloc[0] == 1)
            hit2.append(top.y.iloc[:2].max() == 1)
    bs = pd.Series(best)
    fa = _ap_auroc(pos_frames.reindex(bs.index).to_numpy(), bs.to_numpy())[1]
    out = {"hit1": float(np.mean(hit1)) if hit1 else float("nan"), "hit2": float(np.mean(hit2)) if hit2 else float("nan"),
           "frame_auroc": fa}
    thr = np.inf if prior <= 0 else (-np.inf if prior >= 1 else np.quantile(bs.to_numpy(), 1 - prior))
    flagged_frames = set(bs.index[bs.to_numpy() >= thr])
    for cap in (1, 2):
        flag = np.zeros(len(df), bool)
        for f in flagged_frames:
            g = df[df.f == f].sort_values("s", ascending=False)
            flag[g.index[:cap]] = True
        tp, npred, npos = int((flag & (df.y.to_numpy() == 1)).sum()), int(flag.sum()), int(df.y.sum())
        out[f"pol_cap{cap}"] = 2 * tp / (npred + npos) if npred + npos else 0.0
    return out


def rank_pct(s: np.ndarray) -> np.ndarray:
    return pd.Series(s).rank(pct=True).to_numpy()


# ---------------------------------------------------------------- runs
def external_rows(store: Store, spec: dict, n_pos_hint: int) -> tuple[np.ndarray, np.ndarray] | None:
    if not spec.get("ext"):
        return None
    if "context" in spec["feat"] or "int" in spec["feat"]:
        raise ValueError(f"{spec['name']}: external rows only work with feat=global")
    parts, lab = [], None
    for t in spec["tags"].split("+"):
        e, lab = load_external(store.root, spec["ext"], t)
        parts.append(e)
    E = np.concatenate(parts, 1)
    cls = lab["cls"].to_numpy()
    pos_cls = set(spec["extpos"].split("|")) if spec.get("extpos") else set(lab.loc[lab.y == 1, "cls"])
    neg_cls = set(spec["extneg"].split("|")) if spec.get("extneg") else set(lab.loc[lab.y == 0, "cls"])
    ypos = np.isin(cls, list(pos_cls))
    yneg = np.isin(cls, list(neg_cls))
    rng = np.random.default_rng(0)
    pos_idx = np.flatnonzero(ypos)
    neg_idx = np.flatnonzero(yneg)
    ratio = float(spec["extnegratio"])
    n_neg = min(len(neg_idx), int(round(ratio * len(pos_idx))))
    neg_idx = rng.choice(neg_idx, n_neg, replace=False) if n_neg < len(neg_idx) else neg_idx
    idx = np.concatenate([pos_idx, neg_idx]) if ratio > 0 else pos_idx
    y = np.concatenate([np.ones(len(pos_idx), int), np.zeros(len(idx) - len(pos_idx), int)])
    return E[idx].astype(np.float32), y


def run_one(store: Store, spec: dict, folds: list[int]) -> tuple[pd.DataFrame, np.ndarray]:
    X, n_emb = design(store, spec)
    ext = external_rows(store, spec, int(store.y.sum()))
    oof = np.full(len(store.y), np.nan)
    rows = []
    for k in folds:
        te, tr = np.flatnonzero(store.fold == k), np.flatnonzero(store.fold != k)
        if store.y[te].sum() == 0 or store.y[tr].sum() == 0:
            continue
        Xtr, ytr, gtr = X[tr], store.y[tr], store.group[tr]
        extra = None
        if ext is not None:
            Xe, ye = ext
            Xtr = np.concatenate([Xtr, Xe])
            ytr = np.concatenate([ytr, ye])
            gtr = np.concatenate([gtr, np.full(len(ye), "EXT")])
            extra = np.concatenate([np.ones(len(tr)), np.full(len(ye), float(spec["extw"]))])
        sw = sample_weights(ytr, gtr, spec["w"], extra)
        if sw is None and extra is not None and float(spec["extw"]) != 1.0:
            sw = extra.copy()                                    # class-balanced + external down/up-weighting
        s = fit_predict(Xtr, ytr, X[te], spec, sw, n_emb)
        oof[te] = s
        prior = float(pd.Series(store.y[tr]).groupby(store.frames[tr]).max().mean())
        ap, au = _ap_auroc(store.y[te], s)
        rows.append({"run": spec["name"], "fold": k, "groups": "+".join(sorted(set(store.group[te]))),
                     "n": len(te), "n_pos": int(store.y[te].sum()), "AP": ap, "AUROC": au,
                     **frame_metrics(store.y[te], s, store.frames[te], prior)})
    return pd.DataFrame(rows), oof


def run_ensemble(store: Store, name: str, members: list[np.ndarray], folds: list[int]) -> pd.DataFrame:
    rows = []
    for k in folds:
        te = np.flatnonzero(store.fold == k)
        if store.y[te].sum() == 0 or any(np.isnan(m[te]).any() for m in members):
            continue
        s = np.mean([rank_pct(m[te]) for m in members], 0)
        tr = np.flatnonzero(store.fold != k)
        prior = float(pd.Series(store.y[tr]).groupby(store.frames[tr]).max().mean())
        ap, au = _ap_auroc(store.y[te], s)
        rows.append({"run": name, "fold": k, "groups": "+".join(sorted(set(store.group[te]))), "n": len(te),
                     "n_pos": int(store.y[te].sum()), "AP": ap, "AUROC": au, **frame_metrics(store.y[te], s, store.frames[te], prior)})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, metrics=("AP", "AUROC", "hit1", "hit2", "frame_auroc", "pol_cap1", "pol_cap2")) -> str:
    """Per-run macro mean over the held-out folds plus the AP of every fold."""
    lines = []
    folds = sorted(df.fold.unique())
    head = f"{'run':<28}" + "".join(f"{m:>12}" for m in metrics) + "".join(f"{'AP f' + str(k):>9}" for k in folds)
    lines.append(head)
    for run, g in df.groupby("run", sort=False):
        row = f"{run:<28}" + "".join(f"{g[m].mean():12.3f}" for m in metrics)
        ap = g.set_index("fold").AP
        row += "".join(f"{ap.get(k, float('nan')):9.3f}" for k in folds)
        lines.append(row)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", required=True, choices=("EO", "IR"))
    ap.add_argument("--crops-root", default="work/crops")
    ap.add_argument("--features-root", default="work/features")
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--ens", action="append", default=[])
    ap.add_argument("--folds", type=int, nargs="+")
    ap.add_argument("--out", default="work/group_probe.csv")
    a = ap.parse_args()

    store = Store(a.crops_root, a.features_root, a.modality)
    folds = a.folds or [int(k) for k in sorted(set(store.fold)) if store.y[store.fold == k].sum() > 0]
    print(f"{a.modality}: held-out folds with defects {folds}; positives per scene "
          f"{dict(pd.Series(store.group[store.y == 1]).value_counts())}")
    for k in folds:
        print(f"  fold {k}: scenes {sorted(set(store.group[store.fold == k]))}, {int(store.y[store.fold == k].sum())} defects")
    frames, oofs = [], {}
    for r in a.run:
        spec = parse_spec(r)
        try:
            df, oofs[spec["name"]] = run_one(store, spec, folds)
        except Exception as e:  # noqa: BLE001 - one bad run must not kill the sweep
            print(f"[{spec['name']}] FAILED: {type(e).__name__}: {e}")
            continue
        frames.append(df)
        print(f"[{spec['name']}] AP per fold {df.AP.round(3).tolist()}", flush=True)
    for e in a.ens:
        name, _, members = e.partition("=")
        try:
            df = run_ensemble(store, name, [oofs[m] for m in members.split("+")], folds)
        except KeyError as ex:
            print(f"[{name}] FAILED: missing member {ex}")
            continue
        frames.append(df)
        oofs[name] = np.full(len(store.y), np.nan)
    if not frames:
        print("no results")
        return 1
    res = pd.concat(frames, ignore_index=True)
    res.to_csv(a.out, index=False)
    print()
    print(summarize(res))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

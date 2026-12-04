"""Train the intensity-based hotspot classifier (pvdet.intensity.IntensityClassifier), IR only.

    # submission model: every crop
    python scripts/train_intensity.py --crops-root work/crops --scheme full --out work/models/intensity_IR_full.joblib
    # validation model: folds != 0 of fold_group (use with make_predictions --split train), nested threshold
    python scripts/train_intensity.py --crops-root work/crops --scheme fold_group --fold 2 --out work/models/intensity_IR_group2.joblib

Features: 43 statistics of every module crop (module only, 96x60) minus the median of the OTHER modules of the same frame.
Training data = the clean crops plus --jitter-copies copies whose quads are perturbed like detector boxes (scale/shift/
rotation); frame context is computed inside each copy. Statistics are cached in --cache (stats_c{k}.npy, one file per copy)
so that several folds reuse them. Logistic regression, strong regularisation (C=0.005 by default: the C range 0.001-0.01
was stable in the leave-scene-out probe), class-balanced. The threshold maximises F1 on out-of-fold probabilities of the
remaining scenes (never the held-out fold); the rank policy of scripts/rebuild_submission.py / sweep_policy.py does not use it.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from pvdet.crops import CropDataset  # noqa: E402
from pvdet.frozen import fit_head, head_prob  # noqa: E402
from pvdet.intensity import MARGIN, OUT_HW, diff_design, ir_stats_v2, make_bundle, save_intensity  # noqa: E402

SCHEMES = ("full", "fold_burst", "fold_group")
JITTER = (0.05, 0.05, 2.0)            # scale, shift, rotation (deg): roughly the noise of detector boxes


class JitterStats(Dataset):
    """Statistics of crops from GT quads, optionally jittered (copy 0 = clean)."""

    def __init__(self, meta: pd.DataFrame, copy: int):
        train = copy > 0
        self.crops = CropDataset(meta, "IR", out_hw=OUT_HW, margin=MARGIN, train=train, jitter=JITTER, hflip=False,
                                 vflip=False, color=False, seed=copy)

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, i: int):
        return np.asarray(ir_stats_v2(self.crops.crop(i)), dtype=np.float32)


def copy_stats(meta: pd.DataFrame, copy: int, cache: Path | None, workers: int) -> np.ndarray:
    f = cache / f"stats_c{copy}.npy" if cache else None
    if f is not None and f.exists():
        x = np.load(f)
        if len(x) == len(meta):
            return x
    t0 = time.time()
    dl = DataLoader(JitterStats(meta, copy), batch_size=256, shuffle=False, num_workers=workers)
    x = np.concatenate([b.numpy() for b in dl])
    print(f"copy {copy}: {len(x)} crops, {time.time() - t0:.0f}s", flush=True)
    if f is not None:
        cache.mkdir(parents=True, exist_ok=True)
        np.save(f, x)
    return x


def best_f1_threshold(y, p) -> float:
    from sklearn.metrics import precision_recall_curve
    if len(y) == 0 or y.min() == y.max():
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops-root", default="work/crops")
    ap.add_argument("--scheme", default="full", choices=SCHEMES)
    ap.add_argument("--fold", type=int, default=0, help="held-out fold of --scheme (ignored with --scheme full)")
    ap.add_argument("--cv-scheme", default="fold_group", choices=SCHEMES[1:], help="folds of the threshold OOF with --scheme full")
    ap.add_argument("--C", type=float, default=0.005)
    ap.add_argument("--jitter-copies", type=int, default=2)
    ap.add_argument("--cache", default="work/intensity_cache")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit-frames", type=int, help="only the first N frames (tests)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    meta = pd.read_csv(Path(a.crops_root) / "IR" / "meta.csv")
    cache = Path(a.cache)
    if a.limit_frames:
        keep = meta.frame_id.drop_duplicates().iloc[: a.limit_frames]
        meta = meta[meta.frame_id.isin(keep)].reset_index(drop=True)
        cache = None
    workers = a.workers if a.workers is not None else (0 if sys.platform == "win32" else 4)
    copies = range(1 + a.jitter_copies)
    raw = [copy_stats(meta, k, cache, workers) for k in copies]
    frames, y = meta["frame_id"].to_numpy(), meta["y"].to_numpy().astype(int)
    X = [diff_design(r, frames) for r in raw]                       # context inside each copy
    col = a.cv_scheme if a.scheme == "full" else a.scheme
    fold = meta[col].to_numpy()
    tr = np.arange(len(meta)) if a.scheme == "full" else np.flatnonzero(meta[a.scheme].to_numpy() != a.fold)

    def fit(idx):
        Xs = np.concatenate([x[idx] for x in X])
        ys = np.concatenate([y[idx]] * len(X))
        return fit_head(Xs, ys, a.C, "balanced")

    head = fit(tr)
    oof_idx, oof_p = [], []
    for k in sorted(set(fold[tr])):                                 # threshold: OOF over the remaining scenes only
        va, tr_k = tr[fold[tr] == k], tr[fold[tr] != k]
        if y[va].sum() == 0 or y[tr_k].sum() == 0:
            continue
        oof_idx.append(va)
        oof_p.append(head_prob(fit(tr_k), X[0][va]))
    thr = best_f1_threshold(y[np.concatenate(oof_idx)], np.concatenate(oof_p)) if oof_idx else 0.5
    gm = np.median(raw[0][tr], axis=0)
    bundle = make_bundle(head, thr, gm, {"scheme": a.scheme, "fold": None if a.scheme == "full" else a.fold, "C": a.C,
                                         "jitter_copies": a.jitter_copies, "n_train": int(len(tr)), "n_pos": int(y[tr].sum()),
                                         "threshold_source": f"oof_{col}_excluding_heldout"})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_intensity(bundle, a.out)
    print(f"wrote {a.out}: train {len(tr)} crops ({int(y[tr].sum())} positive), copies {len(X)}, C={a.C}, threshold {thr:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

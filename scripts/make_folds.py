"""Build folds.csv with three 5-fold assignments and print a leakage report.

    python scripts/make_folds.py --data /kaggle/working/data --out folds.csv

Columns:
  fold_frame  stratified K-fold over frames (strata: group x defect type)
  fold_burst  stratified group K-fold; a 'burst' = near-duplicate frames inside one group
  fold_group  whole groups held out together (one defect group per fold)
Frames (EO+IR pair) are never split.
"""
import argparse
import csv
import json
import warnings
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

N_FOLDS = 5
SEED = 42
BURST_DIST = 0.03  # cosine distance (cos >= 0.97) on EO+IR thumbnails; 0.05 = zero leakage but unbalanced folds
LINKAGE = "single"  # chains near-duplicates, so no near-twin of a frame lands in another burst
GROUP_FOLDS = {"G04": 0, "G12": 0, "G01": 1, "G08": 1, "G06": 1, "G02": 2, "G05": 2,
               "G03": 3, "G10": 3, "G07": 4, "G11": 4, "G09": 4}


def thumbnail_features(train: Path, frame_ids: list[str]) -> np.ndarray:
    rows = []
    for f in frame_ids:
        parts = []
        for mod, size in (("EO", (32, 18)), ("IR", (32, 26))):
            im = cv2.imread(str(train / mod / "image" / f"{f}.jpg"), cv2.IMREAD_GRAYSCALE)
            v = cv2.resize(im, size, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            parts.append(v / (np.linalg.norm(v) + 1e-8))
        rows.append(np.concatenate(parts) / np.sqrt(2))
    return np.array(rows)


def defect_flags(train: Path, frame_id: str) -> tuple[bool, bool]:
    def has(mod: str, label: str) -> bool:
        with open(train / mod / "label" / f"{frame_id}.json", encoding="utf-8") as fh:
            return any(s["label"] == label for s in json.load(fh)["shapes"])
    return has("EO", "crack"), has("IR", "hotspot")


def strata(df: pd.DataFrame) -> np.ndarray:
    kind = np.where(df.has_crack & df.has_hotspot, "both",
                    np.where(df.has_crack, "crack", np.where(df.has_hotspot, "hotspot", "none")))
    key = df.group.values + "|" + kind
    for fallback in (lambda i: df.group.values[i] + "|*", lambda i: "small"):
        counts = Counter(key)
        key = np.array([k if counts[k] >= N_FOLDS else fallback(i) for i, k in enumerate(key)])
    return key


def burst_ids(df: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    out = np.zeros(len(df), dtype=int)
    nxt = 0
    for g in sorted(df.group.unique()):
        idx = np.where(df.group.values == g)[0]
        if len(idx) == 1:
            out[idx] = nxt
            nxt += 1
            continue
        lab = fcluster(linkage(x[idx], LINKAGE, metric="cosine"), BURST_DIST, "distance")
        out[idx] = lab - lab.min() + nxt
        nxt = out[idx].max() + 1
    return out


def report(df: pd.DataFrame, x: np.ndarray, col: str) -> None:
    print(f"\n== {col} ==")
    rows = []
    for k in range(N_FOLDS):
        val = df[col].values == k
        sim = x[val] @ x[~val].T
        best = sim.max(axis=1)
        rows.append({"fold": k, "frames": int(val.sum()), "crack": int(df.has_crack[val].sum()),
                     "hotspot": int(df.has_hotspot[val].sum()), "groups": df.group[val].nunique(),
                     "mean_nn_cos": round(float(best.mean()), 3),
                     "pct_nn_over_.95": round(float((best > 0.95).mean() * 100), 1)})
    print(pd.DataFrame(rows).to_string(index=False))
    print("(mean_nn_cos / pct_nn_over_.95: how close validation frames are to their nearest "
          "training frame; higher = more leakage)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--train-dir")
    ap.add_argument("--groups-csv")
    ap.add_argument("--out", default="folds.csv")
    a = ap.parse_args()
    train = Path(a.train_dir or Path(a.data) / "train")
    groups_csv = Path(a.groups_csv or Path(a.data) / "supplement" / "train_groups.csv")

    with open(groups_csv, encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["frame_id"])
    df = pd.DataFrame({"frame_id": [r["frame_id"] for r in rows],
                       "group": [r["group"] for r in rows]})
    flags = [defect_flags(train, f) for f in df.frame_id]
    df["has_crack"] = [c for c, _ in flags]
    df["has_hotspot"] = [h for _, h in flags]
    x = thumbnail_features(train, list(df.frame_id))
    y = strata(df)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df["fold_frame"] = -1
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
        for k, (_, v) in enumerate(skf.split(df, y)):
            df.loc[df.index[v], "fold_frame"] = k

        df["burst_id"] = burst_ids(df, x)
        df["fold_burst"] = -1
        sgkf = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
        for k, (_, v) in enumerate(sgkf.split(df, y, groups=df.burst_id)):
            df.loc[df.index[v], "fold_burst"] = k

    df["fold_group"] = df.group.map(GROUP_FOLDS)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(df)} frames, {df.burst_id.nunique()} bursts")
    for col in ("fold_frame", "fold_burst", "fold_group"):
        report(df, x, col)
    print("\nframes per group per fold_burst:")
    print(pd.crosstab(df.group, df.fold_burst).to_string())


if __name__ == "__main__":
    main()

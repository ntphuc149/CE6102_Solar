"""Low-dimensional hand-crafted statistics of every module crop (scene-robust alternative to a deep embedding).

    python scripts/intensity_features.py --crops-root work/crops --modality IR --out work/features

Writes {out}/{MOD}/intensity/stats.npy (N, F) float32 aligned with meta.csv and names.json. Crops are the usual rectified,
upright module crops at a small fixed size (default 96x60). IR (grayscale, hot = bright): mean, std, percentiles,
tail means, the share of pixels far above the module median, the largest hot blob and the spread of block means.
EO: gray mean / std / percentiles, edge density, Laplacian variance, dark share, saturation, colour channel means.
scripts/group_probe.py turns them into scene-normalised features (minus the median of the other modules of the frame,
divided by the frame MAD) with feat=intensity.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from pvdet.crops import CropDataset  # noqa: E402

from pvdet.intensity import (EO_NAMES, IR_NAMES, V2_NAMES, _grid_means, block_std, eo_stats, ir_stats,  # noqa: E402,F401
                             ir_stats_v2)


class StatsDataset(Dataset):
    def __init__(self, meta: pd.DataFrame, modality: str, out_hw, margin: float, version: str = "v1"):
        self.crops = CropDataset(meta, modality, out_hw=out_hw, margin=margin, train=False)
        self.fn = (ir_stats_v2 if version == "v2" else ir_stats) if modality == "IR" else eo_stats

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, i: int):
        return np.asarray(self.fn(self.crops.crop(i)), dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops-root", default="work/crops")
    ap.add_argument("--modality", required=True, choices=("EO", "IR"))
    ap.add_argument("--out", default="work/features")
    ap.add_argument("--hw", type=int, nargs=2, default=(96, 60))
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--stats", default="v1", choices=("v1", "v2"), help="IR feature set (v2: grid / strips / blobs)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = Path(a.out) / a.modality / "intensity"
    if (out / "stats.npy").exists() and not a.force:
        print(f"{out} exists (use --force to redo)")
        return 0
    meta = pd.read_csv(Path(a.crops_root) / a.modality / "meta.csv")
    if a.limit:
        meta = meta.iloc[: a.limit]
    workers = a.workers if a.workers is not None else (0 if sys.platform == "win32" else 4)
    dl = DataLoader(StatsDataset(meta, a.modality, tuple(a.hw), a.margin, a.stats), batch_size=256, shuffle=False, num_workers=workers)
    rows = []
    for k, b in enumerate(dl):
        rows.append(b.numpy())
        if k % 20 == 0:
            print(f"{sum(len(r) for r in rows)}/{len(meta)}", flush=True)
    x = np.concatenate(rows)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "stats.npy", x)
    names = (V2_NAMES if a.stats == "v2" else IR_NAMES) if a.modality == "IR" else EO_NAMES
    (out / "names.json").write_text(json.dumps(names), encoding="utf-8")
    print(f"{out}: {x.shape}, {len(names)} statistics, finite {bool(np.isfinite(x).all())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

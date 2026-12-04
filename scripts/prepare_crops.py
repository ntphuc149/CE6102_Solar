"""Build the stage-2 per-module metadata (quad, label, folds) for each modality.

    python scripts/prepare_crops.py --train-dir DIR --folds-csv folds.csv --out work/crops
    python scripts/prepare_crops.py --data /kaggle/working/data --out /kaggle/working/crops --modalities EO

Output: {out}/{EO,IR}/meta.csv (one row per module; crops are warped on the fly from `img_path` by
pvdet.crops.CropDataset, so nothing else is written).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pvdet.crops import build_meta  # noqa: E402
from pvdet.data import MODALITIES  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="shorthand: DIR/train")
    ap.add_argument("--train-dir")
    ap.add_argument("--folds-csv", default="folds.csv")
    ap.add_argument("--out", default="work/crops")
    ap.add_argument("--modalities", nargs="+", default=list(MODALITIES), choices=MODALITIES)
    a = ap.parse_args()
    train = Path(a.train_dir or Path(a.data or "data") / "train")
    for mod in a.modalities:
        meta, stats = build_meta(train, a.folds_csv, mod)
        out = Path(a.out) / mod
        out.mkdir(parents=True, exist_ok=True)
        meta.to_csv(out / "meta.csv", index=False)
        pos = meta[meta.y == 1]
        print(f"{mod}: {len(meta)} crops, {len(pos)} positives ({100 * len(pos) / len(meta):.2f}%), "
              f"{pos.frame_id.nunique()} positive frames, {pos.burst_id.nunique()} positive bursts")
        print("  positives per group:", pos.group.value_counts().sort_index().to_dict())
        print("  crops per group    :", meta.group.value_counts().sort_index().to_dict())
        print("  shape kinds / dropped:", dict(stats))
        bad = {k: v for k, v in stats.items() if k.startswith("other_modality")}
        if bad:
            print(f"  WARNING: shapes of the other modality dropped: {bad}")


if __name__ == "__main__":
    main()

"""Convert the labelme train set to an ultralytics OBB dataset (one-class 'module') + fold lists/yamls.

    python scripts/prepare_yolo.py --train-dir DIR --folds-csv folds.csv --out work/yolo
    python scripts/prepare_yolo.py --data /kaggle/working/data --out /kaggle/working/yolo

Output: {out}/{EO,IR}/{images,labels,lists,yaml}; see pvdet/yolo_data.py.
"""
import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pvdet.data import MODALITIES  # noqa: E402
from pvdet.preprocess import ir_to_gray3  # noqa: E402
from pvdet.yolo_data import fold_lists, shapes_to_label_lines, write_lists_and_yamls  # noqa: E402


DEFECT = {"EO": "crack", "IR": "hotspot"}
CLASS_MAP = {m: {"solar_panel": 0, DEFECT[m]: 1} for m in MODALITIES}
NAMES = {m: {0: "solar_panel", 1: DEFECT[m]} for m in MODALITIES}


def copy_image(src: Path, dst: Path, mod: str) -> None:
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    if mod == "IR":
        im = cv2.imread(str(src), cv2.IMREAD_COLOR)
        g = ir_to_gray3(im)
        if g is not im:
            cv2.imwrite(str(dst), g, [cv2.IMWRITE_JPEG_QUALITY, 95])
            return
    shutil.copyfile(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="shorthand: DIR/train (folds default to ./folds.csv)")
    ap.add_argument("--train-dir")
    ap.add_argument("--folds-csv", default="folds.csv")
    ap.add_argument("--out", default="work/yolo")
    ap.add_argument("--modalities", nargs="+", default=list(MODALITIES), choices=MODALITIES)
    ap.add_argument("--no-copy-images", action="store_true", help="labels/lists/yamls only")
    ap.add_argument("--multiclass", action="store_true",
                    help="one-stage dataset: class 0 solar_panel, class 1 = the modality's defect (EO crack, IR hotspot) "
                         "instead of the one-class 'module' dataset")
    a = ap.parse_args()
    train = Path(a.train_dir or Path(a.data or "data") / "train")
    out = Path(a.out)
    frame_ids, folds = fold_lists(a.folds_csv)

    for mod in a.modalities:
        img_dir, lbl_dir = out / mod / "images", out / mod / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        stats: Counter = Counter()
        per_image = []
        for fid in frame_ids:
            with open(train / mod / "label" / f"{fid}.json", encoding="utf-8") as f:
                d = json.load(f)
            lines = shapes_to_label_lines(d["shapes"], d["imageWidth"], d["imageHeight"], stats,
                                          CLASS_MAP[mod] if a.multiclass else None)
            (lbl_dir / f"{fid}.txt").write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")
            per_image.append(len(lines))
            if not a.no_copy_images:
                copy_image(train / mod / "image" / f"{fid}.jpg", img_dir / f"{fid}.jpg", mod)
        write_lists_and_yamls(out, mod, frame_ids, folds, NAMES[mod] if a.multiclass else None)
        print(f"{mod}: {len(frame_ids)} frames, {sum(per_image)} instances, max {max(per_image)}/image, "
              f"shapes: {dict(stats)}")


if __name__ == "__main__":
    main()

"""Build an Ultralytics dataset from the public PV-HSD-2025 zip (hot-spot boxes on DJI Mavic 3T IR images).

    python scripts/pvhsd_prepare.py --zip PV-HSD-2025.zip --out /root/pvhsd_ds

The zip layout is not documented, so images are paired with YOLO label files by file stem anywhere in the archive; a file
whose path contains 'val' goes to the validation list, everything else to training. The R-JPEG files are ordinary JPEGs whose
visible image is the camera's pseudo-colour rendering (the 16-bit radiometric data sits in an extra segment), which is what
the published models were trained on.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

IMG = {".jpg", ".jpeg", ".png"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--palette-copies", nargs="*", default=[], choices=["gray", "inferno"],
                    help="TRAIN images also as grey (luminance) and/or grey -> inferno copies (palette augmentation)")
    a = ap.parse_args()
    out = Path(a.out)
    raw = out / "raw"
    if not raw.exists():
        with zipfile.ZipFile(a.zip) as z:
            z.extractall(raw)
    labels = {p.stem: p for p in raw.rglob("*.txt") if p.stem.lower() not in ("classes", "readme")}
    imgs = [p for p in raw.rglob("*") if p.suffix.lower() in IMG]
    print(f"{len(imgs)} images, {len(labels)} label files; example dirs:", sorted({str(p.parent.relative_to(raw)) for p in imgs})[:8])
    tr, va, missing = [], [], 0
    for p in imgs:
        lab = labels.get(p.stem)
        if lab is None:
            missing += 1
            continue
        # ultralytics finds the label by replacing /images/ with /labels/ in the path: mirror that layout
        split = "val" if "val" in str(p.relative_to(raw)).lower() else "train"
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        dst = out / split / "images" / (p.parent.name + "_" + p.name)
        if not dst.exists():
            dst.symlink_to(p.resolve())
        (out / split / "labels" / (dst.stem + ".txt")).write_text(lab.read_text())
        (va if split == "val" else tr).append(str(dst))
        if split == "train" and a.palette_copies:
            import cv2
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                for pc in a.palette_copies:
                    cp = out / "train" / "images" / f"{dst.stem}_{pc}.jpg"
                    x = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if pc == "gray" else cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
                    cv2.imwrite(str(cp), x, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    (out / "train" / "labels" / f"{cp.stem}.txt").write_text(lab.read_text())
                    tr.append(str(cp))
    if not va:                                                   # no explicit split: hold out every 10th image
        va, tr = tr[::10], [x for i, x in enumerate(tr) if i % 10]
    (out / "train.txt").write_text("\n".join(tr) + "\n")
    (out / "val.txt").write_text("\n".join(va) + "\n")
    (out / "data.yaml").write_text(f"path: {out}\ntrain: {out}/train.txt\nval: {out}/val.txt\nnames:\n  0: hot_spot\n")
    print(f"train {len(tr)}, val {len(va)}, images without labels {missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

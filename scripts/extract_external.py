"""Frozen backbone features of an EXTERNAL module-level image set (Raptor Maps InfraredSolarModules, MIT licence).

    python scripts/extract_external.py --source https://github.com/RaptorMaps/InfraredSolarModules/raw/master/2020-02-14_InfraredSolarModules.zip \
        --backbone vit_large_patch14_dinov2.lvd142m --modality IR --out work/features --name infrared_solar_modules
    python scripts/extract_external.py --source path/to/InfraredSolarModules --backbone ... --summary-only

`--source` is a zip (URL or file) or the extracted folder (module_metadata.json + images/). Every image is one module
(24x40 px for InfraredSolarModules): it is turned upright (portrait), padded by --margin like our rectified crops,
resized to the same input size as extract_features.py would use for this backbone/modality and encoded with the same
frozen model. Output (read by scripts/group_probe.py as `ext=NAME`): {out}/ext/{name}/{tag}/cls.npy, mean.npy,
labels.csv (id, cls, y), info.json. y is 1 for every class listed in --default-pos, 0 for --default-neg, -1 otherwise;
group_probe re-selects classes per run (extpos= / extneg=), so a different class mapping needs no re-extraction.
The images carry no frame context and no scene id; they only help the "does this module look defective" question.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pvdet.classifier import autocast, data_config, default_out_hw, patch_size  # noqa: E402
from pvdet.crops import to_tensor  # noqa: E402

DEFAULT_POS = ["Cell", "Cell-Multi", "Hot-Spot", "Hot-Spot-Multi", "Diode", "Diode-Multi", "Cracking"]
DEFAULT_NEG = ["No-Anomaly"]


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="zip URL, zip file or extracted folder")
    ap.add_argument("--backbone", help="timm backbone (not needed with --summary-only)")
    ap.add_argument("--modality", default="IR", choices=("EO", "IR"), help="selects the default input size")
    ap.add_argument("--out", default="work/features")
    ap.add_argument("--name", default="infrared_solar_modules")
    ap.add_argument("--img-h", type=int)
    ap.add_argument("--img-w", type=int)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="0")
    ap.add_argument("--default-pos", nargs="+", default=DEFAULT_POS)
    ap.add_argument("--default-neg", nargs="+", default=DEFAULT_NEG)
    ap.add_argument("--limit", type=int, help="only the first N images (tests)")
    ap.add_argument("--summary-only", action="store_true", help="print class counts, image sizes, intensity per class; no features")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


class Source:
    """images + metadata from a zip (URL or file) or a folder."""

    def __init__(self, src: str, cache: Path = Path("work/ext_download")):
        self.zf, self.root = None, None
        if src.startswith("http"):
            cache.mkdir(parents=True, exist_ok=True)
            zpath = cache / Path(src).name
            if not zpath.exists():
                print(f"downloading {src} ...")
                urllib.request.urlretrieve(src, zpath)
            src = str(zpath)
        p = Path(src)
        if p.is_file():
            self.zf = zipfile.ZipFile(p)
            names = self.zf.namelist()
            meta = [n for n in names if n.endswith("module_metadata.json")]
            if not meta:
                raise FileNotFoundError("module_metadata.json not found in the zip")
            self.prefix = meta[0][: -len("module_metadata.json")]
            self.meta = json.loads(self.zf.read(meta[0]).decode("utf-8"))
        else:
            hits = list(p.rglob("module_metadata.json"))
            if not hits:
                raise FileNotFoundError(f"module_metadata.json not found under {p}")
            self.root = hits[0].parent
            self.meta = json.loads(hits[0].read_text(encoding="utf-8"))

    def ids(self) -> list[str]:
        return sorted(self.meta, key=lambda k: int(k) if str(k).isdigit() else k)

    def classes(self) -> list[str]:
        return [self.meta[k]["anomaly_class"] for k in self.ids()]

    def read(self, k: str) -> np.ndarray:
        rel = self.meta[k]["image_filepath"]
        if self.zf is not None:
            buf = np.frombuffer(self.zf.read(self.prefix + rel), np.uint8)
            im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        else:
            im = cv2.imread(str(self.root / rel), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(rel)
        return im


def prepare(im: np.ndarray, out_hw: tuple[int, int], margin: float) -> np.ndarray:
    """uint8 BGR (any orientation) -> upright portrait crop of size out_hw with an edge-replicated margin."""
    if im.shape[1] > im.shape[0]:
        im = np.ascontiguousarray(np.rot90(im))
    h, w = im.shape[:2]
    pad_y, pad_x = max(1, round(h * margin)), max(1, round(w * margin))
    im = cv2.copyMakeBorder(im, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    return cv2.resize(im, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_CUBIC)


def summary(src: Source, n: int | None = None) -> None:
    ids = src.ids()[:n]
    cls = np.array([src.meta[k]["anomaly_class"] for k in ids])
    sizes, mean_int = {}, {}
    for c in sorted(set(cls)):
        sel = [k for k, cc in zip(ids, cls) if cc == c][:200]
        ims = [src.read(k) for k in sel]
        sizes[c] = sorted({im.shape[:2] for im in ims})[:3]
        mean_int[c] = float(np.mean([im.mean() for im in ims]))
    print(f"{len(ids)} images")
    for c in sorted(set(cls)):
        print(f"  {c:<16} n={int((cls == c).sum()):>6}  sizes(HxW) {sizes[c]}  mean intensity {mean_int[c]:6.1f}")


def main() -> int:
    a = parse()
    src = Source(a.source)
    if a.summary_only:
        summary(src, a.limit)
        return 0
    if not a.backbone:
        raise SystemExit("--backbone is required (or use --summary-only)")
    from extract_features import build_frozen, encode, tag_of
    dh, dw = default_out_hw(a.backbone, a.modality)
    unit = patch_size(a.backbone)
    img_h = a.img_h or dh
    img_w = a.img_w or (dw if img_h == dh else max(unit, round(img_h / 1.6 / unit) * unit))
    tag = tag_of(a.backbone, (img_h, img_w), (dh, dw))
    out = Path(a.out) / "ext" / a.name / tag
    if (out / "info.json").exists() and not a.force:
        print(f"{out} exists (use --force to redo)")
        return 0
    ids = src.ids()[: a.limit]
    classes = [src.meta[k]["anomaly_class"] for k in ids]
    y = np.array([1 if c in a.default_pos else (0 if c in a.default_neg else -1) for c in classes])
    device = torch.device("cpu" if a.device == "cpu" else f"cuda:{a.device}")
    amp = device.type == "cuda"
    model = build_frozen(a.backbone, (img_h, img_w), not a.no_pretrained)
    mean_, std_ = data_config(model)
    model.to(device)
    patch = unit if "patch" in a.backbone else 1
    cls_l, mean_l = [], []
    for i in range(0, len(ids), a.batch):
        x = torch.stack([to_tensor(prepare(src.read(k), (img_h, img_w), a.margin), mean_, std_) for k in ids[i:i + a.batch]])
        with autocast(device, amp):
            c, m, _ = encode(model, x.to(device), (2, 2), patch)
        cls_l.append(c.cpu().numpy().astype(np.float16))
        mean_l.append(m.cpu().numpy().astype(np.float16))
        if (i // a.batch) % 20 == 0:
            print(f"{i}/{len(ids)}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "cls.npy", np.concatenate(cls_l))
    np.save(out / "mean.npy", np.concatenate(mean_l))
    pd.DataFrame({"id": ids, "cls": classes, "y": y}).to_csv(out / "labels.csv", index=False)
    (out / "info.json").write_text(json.dumps({"backbone": a.backbone, "tag": tag, "out_hw": [img_h, img_w], "margin": a.margin,
                                               "n": len(ids), "default_pos": a.default_pos, "default_neg": a.default_neg,
                                               "source": a.source, "license": "MIT (Raptor Maps InfraredSolarModules)"}, indent=2),
                                   encoding="utf-8")
    print(f"{out}: {len(ids)} images; positives {int((y == 1).sum())}, negatives {int((y == 0).sum())}, dropped {int((y == -1).sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

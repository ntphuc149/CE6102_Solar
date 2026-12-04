"""Extract FROZEN backbone features of every rectified module crop (input of scripts/feature_experiments.py).

    python scripts/extract_features.py --crops-root work/crops --modality EO --backbone vit_base_patch14_dinov2.lvd142m --out work/features
    python scripts/extract_features.py --modality IR --backbone convnext_atto.d2_in1k --fraction 0.1

Writes {out}/{MOD}/{tag}/: cls.npy (N,D), mean.npy (N,D), grid.npy (N,GH*GW,D) (all fp16, raw, unnormalised; rows follow
meta.csv), info.json. cls = CLS token (ViT) or the pooled pre-logits feature (conv nets); mean = mean of the patch tokens /
feature map; grid = patch tokens adaptive-average-pooled to GHxGW (rows x cols of the upright portrait crop).
--fraction f < 1 extracts a random subset of FRAMES (all positive frames kept) and writes rows.npy (meta row indices).
Resume-safe: finished outputs are skipped unless --force. Needs: pip install timm.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from pvdet.classifier import autocast, data_config, default_out_hw, patch_size  # noqa: E402
from pvdet.crops import CropDataset  # noqa: E402

FILES = ("cls.npy", "mean.npy", "grid.npy", "info.json")
FILES_NO_GRID = ("cls.npy", "mean.npy", "info.json")


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops-root", default="work/crops")
    ap.add_argument("--modality", required=True, choices=("EO", "IR"))
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--out", default="work/features")
    ap.add_argument("--img-h", type=int, help="default by family (as train_classifier.py): EO ~320, IR ~224")
    ap.add_argument("--img-w", type=int)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, help="default 0 on Windows, 4 elsewhere")
    ap.add_argument("--device", default="0", help="cuda index or 'cpu'")
    ap.add_argument("--grid", type=int, nargs=2, default=(6, 4), metavar=("GH", "GW"))
    ap.add_argument("--fraction", type=float, default=1.0, help="random fraction of frames (+ all positive frames)")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="fp16 autocast")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (tests only)")
    ap.add_argument("--no-grid", action="store_true",
                    help="do not write grid.npy (N x GH*GW x D, the bulk of the disk use; only PatchCore-style scores need it)")
    ap.add_argument("--degrade", type=int, nargs=2, metavar=("H", "W"),
                    help="simulate a low-resolution source: shrink every crop to HxW (area) and blow it back up (bicubic); "
                         "the tag gets a _degHxW suffix")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def tag_of(backbone: str, hw, default_hw) -> str:
    t = backbone.replace("/", "-")
    return t if tuple(hw) == tuple(default_hw) else f"{t}_{hw[0]}x{hw[1]}"


def degrade(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """Crops (B,3,H,W) -> same shape, but with only hw[0] x hw[1] pixels of information."""
    small = F.interpolate(x, size=tuple(hw), mode="area")
    return F.interpolate(small, size=x.shape[2:], mode="bicubic", align_corners=False)


def build_frozen(backbone: str, hw, pretrained: bool = True) -> torch.nn.Module:
    import timm
    kw = {"num_classes": 0, "pretrained": pretrained}
    try:
        m = timm.create_model(backbone, img_size=tuple(hw), **kw)
    except TypeError:                                          # conv nets take no img_size
        m = timm.create_model(backbone, **kw)
    return m.eval().requires_grad_(False)


@torch.no_grad()
def encode(model: torch.nn.Module, x: torch.Tensor, grid: tuple[int, int], patch: int) -> tuple[torch.Tensor, ...]:
    """(cls (B,D), mean (B,D), grid (B,GH*GW,D)) for one batch; one path for ViT-style (B,T,D) and conv (B,C,H,W)."""
    f = model.forward_features(x)
    if f.ndim == 4:                                            # conv: feature map, pooled head features
        cls, fmap = model.forward_head(f, pre_logits=True), f
    else:
        npre = getattr(model, "num_prefix_tokens", 1)
        cls = f[:, 0] if npre > 0 else model.forward_head(f, pre_logits=True)
        tok = f[:, npre:]
        gh, gw = x.shape[2] // patch, x.shape[3] // patch
        fmap = tok.reshape(len(x), gh, gw, -1).permute(0, 3, 1, 2)
    mean = fmap.mean((2, 3))
    g = F.adaptive_avg_pool2d(fmap.float(), grid).flatten(2).transpose(1, 2)
    return cls.float(), mean.float(), g


def select_rows(meta: pd.DataFrame, fraction: float, seed: int = 0) -> np.ndarray | None:
    if fraction >= 1.0:
        return None
    frames = meta.frame_id.drop_duplicates()
    keep = set(frames.sample(frac=fraction, random_state=seed)) | set(meta[meta.y == 1].frame_id)
    return np.flatnonzero(meta.frame_id.isin(keep).to_numpy())


def main() -> None:
    a = parse()
    meta_path = Path(a.crops_root) / a.modality / "meta.csv"
    meta = pd.read_csv(meta_path)
    dh, dw = default_out_hw(a.backbone, a.modality)
    unit = patch_size(a.backbone)
    img_h = a.img_h or dh
    img_w = a.img_w or (dw if img_h == dh else max(unit, round(img_h / 1.6 / unit) * unit))
    tag = tag_of(a.backbone, (img_h, img_w), (dh, dw))
    if a.degrade:
        tag += f"_deg{a.degrade[0]}x{a.degrade[1]}"
    out = Path(a.out) / a.modality / tag
    if all((out / f).exists() for f in (FILES_NO_GRID if a.no_grid else FILES)) and not a.force:
        print(f"{out} exists (use --force to redo)")
        return
    device = torch.device("cpu" if a.device == "cpu" else f"cuda:{a.device}")
    amp = a.amp and device.type == "cuda"
    rows = select_rows(meta, a.fraction)
    sub = meta if rows is None else meta.iloc[rows].reset_index(drop=True)
    model = build_frozen(a.backbone, (img_h, img_w), not a.no_pretrained)
    mean_, std_ = data_config(model)
    model.to(device)
    ds = CropDataset(sub, a.modality, out_hw=(img_h, img_w), margin=a.margin, train=False, mean=mean_, std=std_)
    workers = a.workers if a.workers is not None else (0 if sys.platform == "win32" else 4)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda")
    patch = unit if "patch" in a.backbone else 1
    n, gh, gw = len(sub), *a.grid
    tmp = out.with_name(out.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=True)
    arrs, pos, t0 = {}, 0, time.time()
    for x, _ in dl:
        if a.degrade:
            x = degrade(x, a.degrade)
        with autocast(device, amp):
            cls, mean, grid = encode(model, x.to(device, non_blocking=True), (gh, gw), patch)
        if not arrs:
            d = cls.shape[1]
            arrs = {"cls": np.lib.format.open_memmap(tmp / "cls.npy", "w+", np.float16, (n, d)),
                    "mean": np.lib.format.open_memmap(tmp / "mean.npy", "w+", np.float16, (n, d))}
            if not a.no_grid:
                arrs["grid"] = np.lib.format.open_memmap(tmp / "grid.npy", "w+", np.float16, (n, gh * gw, d))
        b = len(x)
        for k, v in (("cls", cls), ("mean", mean), ("grid", grid)):
            if k in arrs:
                arrs[k][pos:pos + b] = v.cpu().numpy().astype(np.float16)
        pos += b
        if (pos // a.batch) % 20 == 0:
            print(f"{pos}/{n}  {(time.time() - t0) / pos * 1000:.1f} ms/crop", flush=True)
    assert pos == n, (pos, n)
    for v in arrs.values():
        v.flush()
    del arrs, v
    gc.collect()                                               # release the memmaps (Windows cannot rename open files)
    secs = time.time() - t0
    if rows is not None:
        np.save(tmp / "rows.npy", rows)
    info = {"backbone": a.backbone, "tag": tag, "modality": a.modality, "out_hw": [img_h, img_w], "margin": a.margin,
            "grid": [gh, gw], "D": int(d), "n": n, "n_meta": len(meta), "fraction": a.fraction,
            "pretrained": not a.no_pretrained, "degrade": a.degrade, "has_grid": not a.no_grid, "mean": mean_, "std": std_, "amp": amp, "seconds": secs,
            "ms_per_crop": 1000 * secs / n, "format": 1}
    (tmp / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if out.exists():
        for f in out.iterdir():
            f.unlink()
        out.rmdir()
    tmp.rename(out)
    print(f"{out}: {n} crops, D={d}, {secs:.0f}s ({1000 * secs / n:.1f} ms/crop)")


if __name__ == "__main__":
    main()

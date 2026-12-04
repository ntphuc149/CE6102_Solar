"""Load the labelme train annotations into the scorer's data model."""
from __future__ import annotations

import csv
import json
from pathlib import Path

MODALITIES = ("EO", "IR")


def image_key(split: str, modality: str, frame_id: str) -> str:
    """Submission-style key, e.g. 'train/EO/image/train_0001.jpg'."""
    return f"{split}/{modality}/image/{frame_id}.jpg"


def load_groups(path: str | Path) -> dict[str, str]:
    """frame_id -> group (G01..G12) from supplement/train_groups.csv."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["frame_id"]: r["group"] for r in csv.DictReader(f)}


def load_train_gt(train_dir: str | Path, frame_ids: list[str] | None = None) -> dict:
    """{image_key: [{"label", "points", "reason"}]} for every train frame and modality."""
    train_dir = Path(train_dir)
    if frame_ids is None:
        frame_ids = sorted(p.stem for p in (train_dir / "EO" / "label").glob("*.json"))
    gt = {}
    for mod in MODALITIES:
        for fid in frame_ids:
            with open(train_dir / mod / "label" / f"{fid}.json", encoding="utf-8") as f:
                shapes = json.load(f)["shapes"]
            gt[image_key("train", mod, fid)] = [
                {"label": s["label"], "points": s["points"], "reason": s.get("reason")}
                for s in shapes
            ]
    return gt

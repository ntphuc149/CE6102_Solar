"""Convert labelme annotations to ultralytics OBB labels, list files and data yamls.

Label line: `0 x1 y1 x2 y2 x3 y3 x4 y4` (normalised, clockwise from the top-left-most vertex).
Ultralytics reads any >6-column row as a polygon, then fits a rotated rectangle (minAreaRect).
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

MIN_AREA = 4.0  # px^2; smaller shapes are dropped


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _order_clockwise(pts: np.ndarray) -> np.ndarray:
    """Consistent winding (clockwise on screen, y down) and start vertex (min x+y)."""
    if _signed_area(pts) < 0:  # negative = counter-clockwise on screen
        pts = pts[::-1]
    return np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0)


def shape_to_quad(points, width: int, height: int) -> tuple[np.ndarray | None, str]:
    """Pixel quad (4x2, clipped to the image) for one labelme shape, or None if degenerate.
    Kind: 'ok' | 'rect' (non-4-vertex -> minAreaRect) | 'rect2' (2 points = box) | 'dropped'."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    kind = "ok"
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        kind = "rect2"
    elif len(pts) != 4:
        if len(pts) < 3:
            return None, "dropped"
        pts = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32))).astype(np.float64)
        kind = "rect"
    pts = np.clip(pts, [0, 0], [width, height])
    if abs(_signed_area(pts)) < MIN_AREA:
        return None, "dropped"
    return _order_clockwise(pts), kind


def shapes_to_label_lines(shapes: list[dict], width: int, height: int,
                          stats: dict | None = None, class_map: dict | None = None) -> list[str]:
    """All labels collapse to class 0 (one-class 'module' detector) unless `class_map` {label: class id} is given
    (one-stage multi-class detector; shapes with other labels are skipped and counted as 'other_label').
    Exact duplicates are removed (ultralytics would do so anyway)."""
    lines: list[str] = []
    for s in shapes:
        cid = 0
        if class_map is not None:
            if s["label"] not in class_map:
                if stats is not None:
                    stats["other_label"] = stats.get("other_label", 0) + 1
                continue
            cid = class_map[s["label"]]
        quad, kind = shape_to_quad(s["points"], width, height)
        if stats is not None:
            stats[kind] = stats.get(kind, 0) + 1
        if quad is None:
            continue
        norm = quad / [width, height]
        line = f"{cid} " + " ".join(f"{v:.6f}" for v in norm.ravel())
        if line in lines:
            if stats is not None:
                stats["duplicate"] = stats.get("duplicate", 0) + 1
            continue
        lines.append(line)
    return lines


def obb_label_to_points(line: str, width: int, height: int) -> list[list[float]]:
    """Inverse of one label line -> pixel polygon [[x, y], ...]."""
    v = np.array(line.split()[1:], dtype=np.float64).reshape(-1, 2) * [width, height]
    return v.tolist()


def fold_lists(folds_csv: str | Path) -> tuple[list[str], dict[str, list[int]]]:
    """(frame ids, {scheme: fold per frame}) from folds.csv, frames in file order."""
    with open(folds_csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    schemes = [c for c in rows[0] if c.startswith("fold_")]
    return [r["frame_id"] for r in rows], {s: [int(r[s]) for r in rows] for s in schemes}


def write_lists_and_yamls(root: str | Path, mod: str, frame_ids: list[str],
                          folds: dict[str, list[int]], names: dict[int, str] | None = None) -> None:
    """Write {root}/{mod}/lists/*.txt and yaml/*.yaml (absolute, forward-slash paths)."""
    base = Path(root).resolve() / mod
    lists, yamls = base / "lists", base / "yaml"
    lists.mkdir(parents=True, exist_ok=True)
    yamls.mkdir(parents=True, exist_ok=True)
    paths = [(base / "images" / f"{f}.jpg").as_posix() for f in frame_ids]

    def write_list(name: str, items: list[str]) -> str:
        p = lists / name
        p.write_text("".join(i + "\n" for i in items), encoding="utf-8")
        return p.as_posix()

    def write_yaml(name: str, train: str, val: str, note: str = "") -> None:
        nm = names or {0: "module"}
        text = (f"{note}path: {base.as_posix()}\ntrain: {train}\nval: {val}\nnames:\n"
                + "".join(f"  {i}: {n}\n" for i, n in nm.items()))
        (yamls / name).write_text(text, encoding="utf-8")

    all_list = write_list("all.txt", paths)
    for scheme, assign in folds.items():
        for k in sorted(set(assign)):
            tr = write_list(f"{scheme}_fold{k}_train.txt", [p for p, a in zip(paths, assign) if a != k])
            va = write_list(f"{scheme}_fold{k}_val.txt", [p for p, a in zip(paths, assign) if a == k])
            write_yaml(f"{scheme}_fold{k}.yaml", tr, va)
    note = "# Train on all frames; val is a subset of train, so val metrics are meaningless.\n"
    write_yaml("full.yaml", all_list, (lists / "fold_burst_fold0_val.txt").as_posix(), note)

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import onestage3 as os3  # noqa: E402


def test_content_box_and_all_black():
    img = np.zeros((100, 200, 3), np.uint8)
    img[30:40, 50:80] = 200
    assert os3.content_box(img, margin=5) == (45, 25, 85, 45)
    assert os3.content_box(np.zeros((10, 20, 3), np.uint8)) == (0, 0, 20, 10)


def test_parse_sets():
    assert os3.parse_sets(["epochs=3", "lr0=0.01", "cache=False", "optimizer=AdamW"]) == \
        {"epochs": 3, "lr0": 0.01, "cache": False, "optimizer": "AdamW"}


def test_prepare_crop_keeps_label_alignment(tmp_path):
    for mod, lab in (("EO", "crack"), ("IR", "hotspot")):
        (tmp_path / "train" / mod / "image").mkdir(parents=True)
        (tmp_path / "train" / mod / "label").mkdir(parents=True)
        img = np.zeros((200, 300, 3), np.uint8)
        img[50:150, 100:200] = 180
        cv2.imwrite(str(tmp_path / "train" / mod / "image" / "train_0001.jpg"), img)
        shapes = [{"label": lab, "points": [[100, 50], [200, 50], [200, 150], [100, 150]], "shape_type": "polygon"}]
        (tmp_path / "train" / mod / "label" / "train_0001.json").write_text(
            json.dumps({"shapes": shapes, "imageWidth": 300, "imageHeight": 200}))
    out = tmp_path / "ds"
    os3.prepare(SimpleNamespace(data=str(tmp_path), out=str(out), modalities=["EO", "IR"], crop=True, cmap_copies=False, oversample_defect=1))
    for name, cid in (("EO_train_0001", 1), ("IR_train_0001", 2)):
        h, w = cv2.imread(str(out / "images" / f"{name}.jpg")).shape[:2]
        assert (h, w) == (100 + 2 * os3.MARGIN, 100 + 2 * os3.MARGIN)
        v = (out / "labels" / f"{name}.txt").read_text().split()
        assert int(v[0]) == cid
        q = np.array(v[1:], float).reshape(4, 2) * [w, h]
        assert np.allclose(q.min(0), [os3.MARGIN, os3.MARGIN], atol=1.5)
    assert "2: hotspot" in (out / "data.yaml").read_text()


def test_prepare_cmap_copies_and_oversampling(tmp_path):
    for mod, lab in (("EO", "crack"), ("IR", "hotspot")):
        (tmp_path / "train" / mod / "image").mkdir(parents=True)
        (tmp_path / "train" / mod / "label").mkdir(parents=True)
        img = np.zeros((200, 300, 3), np.uint8)
        img[50:150, 100:200] = 120
        for fid, shapes in (("train_0001", [{"label": lab, "points": [[100, 50], [200, 50], [200, 150], [100, 150]]}]),
                            ("train_0002", [{"label": "solar_panel", "points": [[100, 50], [200, 50], [200, 150], [100, 150]]}])):
            cv2.imwrite(str(tmp_path / "train" / mod / "image" / f"{fid}.jpg"), img)
            (tmp_path / "train" / mod / "label" / f"{fid}.json").write_text(
                json.dumps({"shapes": shapes, "imageWidth": 300, "imageHeight": 200}))
    out = tmp_path / "ds"
    os3.prepare(SimpleNamespace(data=str(tmp_path), out=str(out), modalities=["EO", "IR"], crop=False, cmap_copies=True, oversample_defect=3))
    names = sorted(p.stem for p in (out / "images").glob("*.jpg"))
    # EO: defect frame x3 + normal frame; IR: (orig + cm) x3 for the defect frame + (orig + cm) for the normal frame
    assert len(names) == (3 + 1) + (6 + 2)
    assert "IR_train_0001_cm" in names and "IR_train_0001_cm_os1" in names and "IR_train_0002_cm" in names
    assert not any(n.startswith("EO") and "_cm" in n for n in names)
    assert len((out / "train.txt").read_text().splitlines()) == len(names)
    cm = cv2.imread(str(out / "images" / "IR_train_0001_cm.jpg"))
    assert cm[..., 0].tolist() == cm[..., 2].tolist() and abs(int(cm[100, 150, 0]) - 120) > 5   # grey, but a different tone curve


def test_prepare_color_copies_keep_colour(tmp_path):
    (tmp_path / "train" / "IR" / "image").mkdir(parents=True)
    (tmp_path / "train" / "IR" / "label").mkdir(parents=True)
    img = np.zeros((200, 300, 3), np.uint8)
    img[50:150, 100:200] = 150
    cv2.imwrite(str(tmp_path / "train" / "IR" / "image" / "train_0001.jpg"), img)
    (tmp_path / "train" / "IR" / "label" / "train_0001.json").write_text(json.dumps(
        {"shapes": [{"label": "hotspot", "points": [[100, 50], [200, 50], [200, 150], [100, 150]]}], "imageWidth": 300, "imageHeight": 200}))
    out = tmp_path / "ds"
    os3.prepare(SimpleNamespace(data=str(tmp_path), out=str(out), modalities=["IR"], crop=True, cmap_copies=False,
                                color_copies=["INFERNO", "HOT"], oversample_defect=1))
    names = sorted(p.stem for p in (out / "images").glob("*.jpg"))
    assert names == ["IR_train_0001", "IR_train_0001_chot", "IR_train_0001_cinferno"]
    c = cv2.imread(str(out / "images" / "IR_train_0001_cinferno.jpg")).astype(int)
    assert np.abs(c[..., 0] - c[..., 2]).max() > 20                     # really in colour
    assert os3.load_image(out / "images" / "IR_train_0001_cinferno.jpg", "IR", True).shape == c.shape

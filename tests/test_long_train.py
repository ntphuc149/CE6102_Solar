import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import long_train as lt  # noqa: E402

PANEL = {"name": "EO", "kind": "panel", "modalities": ["EO"], "model": "yolo26l-obb.pt", "epochs": 100, "imgsz": 1280,
         "batch": 4, "device": "0", "extra": ["hsv_v=0.7", "freeze=10"], "infer": [["EO", 1600]]}
ONE = {"name": "joint", "kind": "onestage", "modalities": ["EO", "IR"], "model": "yolo26x-obb.pt", "epochs": 300,
       "imgsz": 1280, "batch": 2, "device": "0,1", "crop": True, "infer": [[["EO", "IR"], 1280]]}


def test_train_commands_fresh_and_resume():
    w = Path("/w")
    c = lt.train_cmd(PANEL, w, False, 4)
    assert "train_detector.py" in c and "--scheme full" in c and "--epochs 100" in c and "--set hsv_v=0.7 freeze=10" in c
    assert lt.train_cmd(PANEL, w, True, 4).endswith("--resume") and "--epochs" not in lt.train_cmd(PANEL, w, True, 4)
    c = lt.train_cmd(ONE, w, False, 2)
    assert "onestage3.py train" in c and "--device 0,1" in c and "yolo26x-obb.pt" in c and "--batch 2" in c
    assert lt.train_cmd(ONE, w, True, 2).endswith("--resume")


def test_predict_commands():
    (c, f), = lt.predict_cmds(PANEL, Path("/w"), Path("/d"))
    assert "--modalities EO --imgsz 1600" in c and "--crop" not in c and f == "dets_EO.json"
    (c, f), = lt.predict_cmds(ONE, Path("/w"), Path("/d"))
    assert "--modalities EO IR --imgsz 1280" in c and "--crop" in c and "--device 0 " in c and f == "dets_EO_IR.json"


def test_epochs_done(tmp_path):
    p = tmp_path / "results.csv"
    assert lt.epochs_done(p) == 0
    p.write_text("epoch,loss\n1,0.5\n2,0.4\n")
    assert lt.epochs_done(p) == 2

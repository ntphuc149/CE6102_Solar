import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import extract_external as ee  # noqa: E402
import extract_features as ef  # noqa: E402
import intensity_features as inf  # noqa: E402


def make_zip(path, n_per=4):
    classes = ["Cell", "No-Anomaly", "Vegetation"]
    meta, rng = {}, np.random.default_rng(0)
    with zipfile.ZipFile(path, "w") as z:
        k = 0
        for c in classes:
            for _ in range(n_per):
                im = rng.integers(0, 255, (24, 40) if k % 2 else (40, 24), dtype=np.uint8)     # both orientations
                ok, buf = cv2.imencode(".jpg", im)
                z.writestr(f"InfraredSolarModules/images/{k}.jpg", buf.tobytes())
                meta[str(k)] = {"image_filepath": f"images/{k}.jpg", "anomaly_class": c}
                k += 1
        z.writestr("InfraredSolarModules/module_metadata.json", json.dumps(meta))


def test_prepare_is_upright_and_sized():
    out = ee.prepare(np.zeros((24, 40, 3), np.uint8), (224, 140), 0.1)          # landscape -> rotated to portrait
    assert out.shape == (224, 140, 3)
    assert ee.prepare(np.zeros((40, 24, 3), np.uint8), (64, 40), 0.1).shape == (64, 40, 3)


def test_degrade_keeps_shape_and_removes_detail():
    x = torch.randn(2, 3, 64, 40)
    d = ef.degrade(x, (8, 5))
    assert d.shape == x.shape and d.std() < x.std()


def test_source_and_extraction_roundtrip(tmp_path):
    zp = tmp_path / "ism.zip"
    make_zip(zp)
    src = ee.Source(str(zp))
    assert src.classes().count("Cell") == 4 and len(src.ids()) == 12
    sys.argv = ["x", "--source", str(zp), "--backbone", "convnext_atto", "--out", str(tmp_path / "f"), "--device", "cpu",
                "--no-pretrained", "--batch", "5"]
    assert ee.main() == 0
    d = next((tmp_path / "f" / "ext" / "infrared_solar_modules").iterdir())
    lab = pd.read_csv(d / "labels.csv")
    assert lab.y.tolist().count(1) == 4 and lab.y.tolist().count(0) == 4 and lab.y.tolist().count(-1) == 4   # Vegetation dropped
    assert np.load(d / "cls.npy").shape[0] == 12 and np.isfinite(np.load(d / "mean.npy").astype(np.float32)).all()


def test_intensity_stats_shapes_and_hot_signal():
    rng = np.random.default_rng(0)
    cold = np.full((96, 60, 3), 80, np.uint8)
    hot = cold.copy(); hot[30:60, 20:40] = 250
    a, b = inf.ir_stats(cold), inf.ir_stats(hot)
    assert len(a) == len(inf.IR_NAMES) and len(inf.eo_stats(rng.integers(0, 255, (96, 60, 3), dtype=np.uint8))) == len(inf.EO_NAMES)
    assert b[inf.IR_NAMES.index("max")] > a[inf.IR_NAMES.index("max")] and b[inf.IR_NAMES.index("blob_frac")] > 0.1


def test_ir_stats_v2_names_and_strip_signal():
    cold = np.full((96, 60, 3), 80, np.uint8)
    strip = cold.copy(); strip[:, 40:60] = 200                     # one hot vertical third (a bypass-diode string)
    a, b = inf.ir_stats_v2(cold), inf.ir_stats_v2(strip)
    assert len(a) == len(inf.V2_NAMES) == len(b) and np.isfinite(a).all() and np.isfinite(b).all()
    i = inf.V2_NAMES.index("col3_range")
    assert a[i] == 0 and b[i] > 50
    assert b[inf.V2_NAMES.index("blob_20")] > 0.25

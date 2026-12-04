import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pvdet import intensity as it  # noqa: E402
from pvdet.frozen import fit_head  # noqa: E402
from pvdet.pipeline import CLASSIFIER_FACTORIES, load_module_classifier  # noqa: E402


def quad(x, y, w=60, h=96):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def image_with_hot_module():
    img = np.full((300, 400, 3), 90, np.uint8)
    img[100:196, 150:210] = 90
    img[110:170, 160:200] = 230                       # large hot block inside module 2
    return img


def toy_bundle(seed=0):
    rng = np.random.default_rng(seed)
    cold, hot = np.full((96, 60, 3), 90, np.uint8), np.full((96, 60, 3), 90, np.uint8)
    hot[10:70, 10:50] = 230
    rows, y, ids = [], [], []
    for f in range(25):                                # 25 frames: three cold modules and one hot module each
        for k in range(4):
            img = (hot if k == 3 else cold) + rng.integers(0, 3, cold.shape, dtype=np.uint8)
            rows.append(it.ir_stats_v2(img)); y.append(int(k == 3)); ids.append(f)
    raws, y = np.asarray(rows, np.float32), np.asarray(y)
    head = fit_head(it.diff_design(raws, np.asarray(ids)), y, 0.01, "balanced")
    return it.make_bundle(head, 0.5, np.median(raws, 0), {"toy": True})


def test_diff_design_uses_other_modules_and_global_fallback():
    raw = np.array([[1.0], [2.0], [10.0], [5.0]], np.float32)
    d = it.diff_design(raw, np.array([0, 0, 0, 1]), np.array([4.0], np.float32))
    # frame_context uses torch.median (lower middle value) over the OTHER modules, identically in training and inference
    assert d[0, 0] == 1 - 2 and d[2, 0] == 10 - 1
    assert d[3, 0] == 5 - 4                            # single module in its frame -> global median


def test_classifier_ranks_hot_module_and_handles_empty(tmp_path):
    clf = it.IntensityClassifier(toy_bundle())
    img = image_with_hot_module()
    quads = [quad(20, 20), quad(150, 100), quad(300, 150), quad(20, 150)]      # module 1 (index 1) contains the hot block
    out = clf.predict(img, quads)
    assert out["prob"].shape == (4,) and out["cat_probs"] is None
    assert int(np.argmax(out["prob"])) == 1 and out["prob"][1] > 0.5 > out["prob"][0]
    e = clf.predict(img, [])
    assert e["prob"].shape == (0,) and e["cat_probs"] is None
    p = tmp_path / "m.joblib"
    it.save_intensity(clf.bundle, p)
    spec = {"type": "intensity", "path": str(p)}
    assert "intensity" in CLASSIFIER_FACTORIES
    loaded = load_module_classifier(spec, "IR")
    assert np.allclose(loaded.predict(img, quads)["prob"], out["prob"])
    gray = img[..., 0]                                  # 2-D gray input is accepted
    assert clf.predict(gray, quads)["prob"].shape == (4,)


def test_colormapped_ir_image_goes_through_gray_conversion():
    import cv2
    clf = it.IntensityClassifier(toy_bundle())
    g = image_with_hot_module()[..., 0]
    cm = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
    quads = [quad(20, 20), quad(150, 100), quad(300, 150)]
    assert int(np.argmax(clf.predict(cm, quads)["prob"])) == 1

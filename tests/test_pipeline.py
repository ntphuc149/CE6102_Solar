import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from pvdet import pipeline as pl
from pvdet.pipeline import (Pipeline, load_module_classifier, make_objects, register_classifier, validate_config,
                            validate_submission, write_submission)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

TABLE = {"categories": {"eo_a": "裂紋 A", "eo_b": "裂紋 B", "ir_a": "熱斑 A", "ir_b": "熱斑 B"},
         "modality": {"eo_a": "EO", "eo_b": "EO", "ir_a": "IR", "ir_b": "IR"},
         "default": {"EO": "eo_a", "IR": "ir_a"}}
CFG = {"detector": {"EO": {"weights": "a.pt"}, "IR": {"weights": "b.pt", "conf": 0.4}},
       "classifier": {"EO": {"type": "finetuned", "path": "c.pt", "threshold": 0.6}}, "text": {"table": "t.json"}}


def quad(x, y, w=40, h=20):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


class FakeClf:
    def __init__(self, modality, probs, cats=None, categories=()):
        self.modality, self.categories = modality, list(categories)
        self._p, self._c = np.asarray(probs, float), cats

    def predict(self, img, quads):
        n = len(quads)
        return {"prob": self._p[:n], "cat_probs": None if self._c is None else np.asarray(self._c)[:n]}


def test_config_defaults_and_errors():
    c = validate_config(CFG)
    assert c["detector"]["EO"]["imgsz"] == 1280 and c["classifier"]["IR"]["type"] == "none"
    assert c["classifier"]["EO"]["threshold"] == 0.6
    for bad in ({}, {"detector": {"EO": {"weights": "a"}}},
                {"detector": {"EO": {"weights": "a", "bogus": 1}, "IR": {"weights": "b"}}},
                {**CFG, "classifier": {"EO": {"type": "nope"}}},
                {**CFG, "classifier": {"EO": {"type": "finetuned"}}},
                {**CFG, "classifier": {"EO": {"type": "finetuned", "path": "x", "threshold": 2}}},
                {"detector": CFG["detector"], "classifier": CFG["classifier"]}):
        with pytest.raises(ValueError):
            validate_config(bad)
    validate_config({"detector": CFG["detector"]})          # no classifier, no table: stage-1 baseline


def test_labels_reasons_default_and_min_conf():
    boxes = [{"points": quad(0, 0)}, {"points": quad(50, 0)}, {"points": quad(100, 0)}]
    cats = [[0.1, 0.9], [0.6, 0.4], [0.5, 0.5]]
    objs, _ = make_objects(boxes, [0.9, 0.2, 0.7], cats, ["eo_a", "eo_b"], "EO", 0.5, TABLE, 0.0)
    assert [o["label"] for o in objs] == ["crack", "solar_panel", "crack"]
    assert objs[0]["reason"] == "裂紋 B" and "reason" not in objs[1] and objs[2]["reason"] == "裂紋 A"
    objs, _ = make_objects(boxes, [0.9, 0.9, 0.9], cats, ["eo_a", "eo_b"], "EO", 0.5, TABLE, 0.8)
    assert [o["reason"] for o in objs] == ["裂紋 B", "裂紋 A", "裂紋 A"]          # low category confidence -> default
    objs, _ = make_objects(boxes, [0.9, 0.1, 0.9], None, [], "IR", 0.5, TABLE)   # no category head -> default
    assert [o["label"] for o in objs] == ["hotspot", "solar_panel", "hotspot"] and objs[0]["reason"] == "熱斑 A"
    objs, _ = make_objects(boxes, None, None, [], "IR", 0.5, None)               # type none
    assert {o["label"] for o in objs} == {"solar_panel"}


def test_validate_submission():
    good = {"k": [{"label": "crack", "points": quad(0, 0), "reason": "x"}, {"label": "solar_panel", "points": quad(1, 1)}]}
    assert validate_submission(good, ["k"]) == []
    assert validate_submission(good, ["k", "m"])
    for obj in ({"label": "Crack", "points": quad(0, 0)}, {"label": "module", "points": quad(0, 0)},
                {"label": "crack", "points": [[0, 0]]}, {"label": "crack", "points": [[float("nan"), 0], [1, 1]]},
                {"label": "crack", "points": [[float("inf"), 0], [1, 1]]},
                {"label": "crack", "points": quad(0, 0), "reason": "x" * 501}):
        assert validate_submission({"k": [obj]})
    with pytest.raises(ValueError):
        write_submission({"k": [{"label": "crack", "points": [[float("nan"), 0], [1, 1]]}]}, "unused.json")


def test_registry_and_frozen_stub(monkeypatch):
    assert load_module_classifier({"type": "none"}, "EO") is None
    stub = FakeClf("IR", [0.9])
    monkeypatch.setitem(pl.CLASSIFIER_FACTORIES, "frozen", lambda spec, m, d: stub)
    assert load_module_classifier({"type": "frozen", "path": "x"}, "IR") is stub
    with pytest.raises(ValueError):
        load_module_classifier({"type": "frozen", "path": "x"}, "EO")             # modality mismatch
    monkeypatch.setitem(pl.CLASSIFIER_FACTORIES, "mine", lambda spec, m, d: FakeClf(m, [0.5]))
    assert load_module_classifier({"type": "mine"}, "EO").modality == "EO"
    with pytest.raises(ValueError):
        load_module_classifier({"type": "zzz"}, "EO")
    assert callable(register_classifier)


def test_full_run_with_fakes_and_output_file(tmp_path):
    keys = ["test/EO/image/test_001.jpg", "test/EO/image/test_002.jpg", "test/IR/image/test_001.jpg",
            "test/IR/image/test_002.jpg", "test/IR/image/test_003.jpg"]
    paths = {}
    for k in keys[:4]:
        p = tmp_path / k.replace("/", "_")
        cv2.imwrite(str(p), np.full((100, 200, 3), 90, np.uint8))
        paths[k] = str(p)
    paths[keys[4]] = str(tmp_path / "missing.jpg")        # its detector call fails

    def det(paths_):
        out = {}
        for p in paths_:
            if "missing" in p:
                raise FileNotFoundError(p)
            empty = "EO" in Path(p).name and "test_002" in p
            out[p] = [] if empty else [{"points": quad(10 + 60 * i, 10), "conf": c} for i, c in enumerate([0.9, 0.1])]
        return out

    cfg = validate_config({"detector": {"EO": {"weights": "a", "conf": 0.3}, "IR": {"weights": "b", "conf": 0.05}},
                           "classifier": {"EO": {"type": "none"}, "IR": {"type": "none"}}})
    pipe = Pipeline(cfg, {"EO": det, "IR": det},
                    {"EO": FakeClf("EO", [0.8, 0.8], [[0.2, 0.8], [0.9, 0.1]], ["eo_a", "eo_b"]),
                     "IR": FakeClf("IR", [0.9, 0.1])}, TABLE)
    sub = pipe.run([(k, paths[k]) for k in keys])
    assert set(sub) == set(keys)
    assert [o["label"] for o in sub[keys[0]]] == ["crack"] and sub[keys[0]][0]["reason"] == "裂紋 B"   # 0.1 box < conf
    assert sub[keys[1]] == []
    assert [o["label"] for o in sub[keys[2]]] == ["hotspot", "solar_panel"] and sub[keys[2]][0]["reason"] == "熱斑 A"
    assert sub[keys[4]] == [] and pipe.failures and pipe.failures[0][0] == keys[4]
    s0 = pipe.scores[keys[0]]                                  # raw scores of every kept box, for offline re-thresholding
    assert s0["mod"] == "EO" and [b["prob"] for b in s0["boxes"]] == [0.8]            # the 0.1-conf box is dropped before classification
    assert s0["boxes"][0]["cat"] == [0.2, 0.8] and pipe.scores[keys[2]]["boxes"][1]["cat"] is None
    json.dumps(pipe.scores)                                    # JSON-serialisable
    out = tmp_path / "sub.json"
    write_submission(sub, out, keys)
    raw = out.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and "裂紋 B".encode("utf-8") in raw     # BOM-free, not \u-escaped
    back = json.loads(raw.decode("utf-8"))
    assert back == json.loads(json.dumps(sub))
    assert all(isinstance(v, float) for objs in back.values() for o in objs for pt in o["points"] for v in pt)


def test_classifier_failure_keeps_boxes():
    class Boom(FakeClf):
        def predict(self, img, quads):
            raise RuntimeError("boom")

    cfg = validate_config({"detector": {"EO": {"weights": "a"}, "IR": {"weights": "b"}}})
    with tempfile.TemporaryDirectory() as d:
        p = str(Path(d) / "x.jpg")
        cv2.imwrite(p, np.zeros((50, 50, 3), np.uint8))
        pipe = Pipeline(cfg, {"EO": lambda ps: {q: [{"points": quad(1, 1), "conf": 0.9}] for q in ps}, "IR": None},
                        {"EO": Boom("EO", [])}, TABLE)
        sub = pipe.run([("test/EO/image/a.jpg", p)])
    assert sub["test/EO/image/a.jpg"][0]["label"] == "solar_panel" and "boom" in pipe.failures[0][1]


def test_keys_coverage_from_csv_helpers(tmp_path):
    import make_predictions as mp
    csv_path = tmp_path / "test_images.csv"
    csv_path.write_text("filename\ntest/EO/image/test_001.jpg\ntest/IR/image/test_001.jpg\ntest/IR/image/test_002.jpg\n",
                        encoding="utf-8")
    keys = mp.read_test_keys(csv_path)
    assert len(keys) == 3
    assert mp.limit_keys(keys, 2) == ["test/EO/image/test_001.jpg", "test/IR/image/test_001.jpg"]
    assert validate_submission({k: [] for k in keys}, keys) == []
    assert validate_submission({keys[0]: []}, keys)

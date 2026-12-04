"""Common interface of the stage-2 module classifiers used by the inference pipeline.

A classifier is bound to ONE modality. Given the full image and the quadrilaterals of the modules found by the stage-1
detector it returns, for every module, the probability that it is defective (EO: crack, IR: hotspot) and, optionally,
the probabilities of the root-cause categories among the defect classes.

Implementations: pvdet.pipeline.FinetunedClassifier (timm checkpoint of scripts/train_classifier.py) and
pvdet.frozen.FrozenClassifier (frozen DINOv2 features + logistic regression, scripts/train_frozen.py).
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class ModuleClassifier(Protocol):
    modality: str                 # "EO" or "IR"
    categories: list[str]         # defect categories in the column order of cat_probs ([] if there is no category head)

    def predict(self, img_bgr: np.ndarray, quads: list) -> dict:
        """quads: list of 4x2 point lists in pixel coordinates of `img_bgr` (any order; pvdet.rectify.order_quad is used).

        Returns {"prob": float ndarray (n,) in [0, 1] = P(defective),
                 "cat_probs": float ndarray (n, len(categories)) rows summing to 1, or None}.
        With zero quads it must return empty arrays, not raise. IR images that are not gray are converted with
        pvdet.preprocess.ir_to_gray3 inside the classifier."""
        ...


def check_output(out: dict, n: int, n_categories: int) -> dict:
    """Validate/normalise the dict returned by a classifier (used by the pipeline and by tests)."""
    prob = np.asarray(out["prob"], dtype=np.float64).reshape(-1)
    if prob.shape != (n,) or not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError(f"prob must have shape ({n},) with values in [0, 1], got {prob.shape}")
    cp = out.get("cat_probs")
    if cp is not None:
        cp = np.asarray(cp, dtype=np.float64).reshape(n, n_categories)
    return {"prob": prob, "cat_probs": cp}

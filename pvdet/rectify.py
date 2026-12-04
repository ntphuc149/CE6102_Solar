"""Warp one module (a quadrilateral) to an upright, fixed-size crop for the stage-2 classifier."""
from __future__ import annotations

import cv2
import numpy as np


def order_quad(points) -> np.ndarray:
    """4 corners as float32 [[x, y]] x4: clockwise on screen, first = top-left-most, and the first edge
    (corner 0 -> 1) is the SHORT side, so the module is upright in portrait orientation after warping."""
    p = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p))
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])      # y down => increasing angle = clockwise
    p = p[np.argsort(ang)]
    p = np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)
    if np.linalg.norm(p[1] - p[0]) > np.linalg.norm(p[3] - p[0]):   # first edge longer than the second
        p = np.roll(p, -1, axis=0)
    return p.astype(np.float32)


def rectify(img: np.ndarray, quad, out_hw: tuple[int, int] = (256, 160), margin: float = 0.1,
            border_value: int = 0) -> np.ndarray:
    """Perspective-warp `quad` to the centre of an (H, W) crop; `margin` is the extra context kept on every
    side as a fraction of the module size (so the module itself occupies 1/(1+2*margin) of each axis).
    Pixels outside the image (and the de-identified black background) stay `border_value`."""
    h, w = out_hw
    mx, my = w * margin / (1 + 2 * margin), h * margin / (1 + 2 * margin)
    dst = np.array([[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(order_quad(quad), dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(border_value,) * 3)


def jitter_quad(quad, rng: np.random.Generator, scale: float = 0.1, shift: float = 0.1, rot_deg: float = 3.0):
    """Random similarity jitter of a quad (stands in for detector box noise): scale and shift as fractions of the
    module size, rotation in degrees about the quad centre."""
    q = order_quad(quad)
    c = q.mean(axis=0)
    w, h = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
    s = 1 + rng.uniform(-scale, scale, size=2)                      # independent scale along the two module axes
    t = rng.uniform(-shift, shift, size=2) * np.array([w, h])
    a = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    ex = (q[1] - q[0]) / (w + 1e-6)
    ey = np.array([-ex[1], ex[0]], dtype=np.float32)                # orthonormal basis (skewed quads stay exact)
    if ey @ (q[3] - q[0]) < 0:
        ey = -ey
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    out = []
    for p in q:
        d = p - c
        u, v = (d @ ex) * s[0], (d @ ey) * s[1]                     # coordinates along the module axes
        out.append(c + rot @ (u * ex + v * ey) + t[0] * ex + t[1] * ey)
    return np.array(out, dtype=np.float32)

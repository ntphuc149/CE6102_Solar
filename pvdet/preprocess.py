"""Image preprocessing shared by dataset preparation and inference."""
import cv2
import numpy as np


def ir_to_gray3(img_bgr: np.ndarray) -> np.ndarray:
    """IR images -> 3-channel grayscale (luminance).

    Train IR is already grayscale (R=G=B); about 29% of the test IR images use a colormap
    (inferno-like, hot = bright). Using the same luminance conversion for train and test
    removes that colour domain shift. Already-gray inputs are returned unchanged.
    """
    if img_bgr.ndim == 2:
        return cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    b, g, r = img_bgr[..., 0], img_bgr[..., 1], img_bgr[..., 2]
    if np.array_equal(b, g) and np.array_equal(g, r):
        return img_bgr
    return cv2.cvtColor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

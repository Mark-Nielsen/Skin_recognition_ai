import cv2
import numpy as np

from chseed.data.preprocess import iou, register_to_template


def test_registration_recovers_shift():
    tmpl = np.zeros((120, 300), np.uint8)
    cv2.fillPoly(tmpl, [np.array([[20, 30], [260, 25], [280, 70], [150, 100], [30, 90]], np.int32)], 1)
    tmpl = tmpl.astype(bool)
    rgba = np.zeros((120, 300, 4), np.uint8)
    rgba[tmpl] = (200, 100, 50, 255)
    shifted = cv2.warpAffine(rgba, np.float32([[1, 0, 6], [0, 1, -4]]), (300, 120))
    assert iou(shifted[..., 3] > 127, tmpl) < 0.99
    out = register_to_template(shifted, tmpl, 127)
    assert iou(out[..., 3] > 127, tmpl) >= 0.99

"""Single preprocessing function for training and driving (same code path both ways).

120x160 RGB camera -> crop sky/trees (top 40 rows) -> resize to 66x200 (NVIDIA 2016 input size)
-> YUV (as in the paper) -> uint8 HWC. Normalisation to [-1, 1] happens inside the model.
"""
import numpy as np
from PIL import Image

CROP_TOP = 40
OUT_H, OUT_W = 66, 200


def preprocess(rgb: np.ndarray) -> np.ndarray:
    img = Image.fromarray(rgb[CROP_TOP:]).resize((OUT_W, OUT_H), Image.BILINEAR)
    return np.array(img.convert("YCbCr"), dtype=np.uint8)

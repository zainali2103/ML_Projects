"""
Late fusion: combine Random Forest class probabilities with CNN image probabilities.
"""
from typing import Optional

import numpy as np


def rf_proba_vector_6(model, X_df) -> np.ndarray:
    """
    Map sklearn predict_proba output to a fixed length-6 vector for classes 1..6
    (handles forests trained on a subset of classes).
    """
    probs = model.predict_proba(X_df)[0]
    classes = np.atleast_1d(model.classes_).astype(int)
    full = np.zeros(6, dtype=np.float64)
    for i, c in enumerate(classes):
        j = int(c) - 1
        if 0 <= j < 6:
            full[j] = float(probs[i])
    s = full.sum()
    if s > 0:
        full /= s
    else:
        full[:] = 1.0 / 6.0
    return full


def fuse_probabilities(
    p_sensor: np.ndarray,
    p_image: Optional[np.ndarray],
    weight_sensor: float = 0.5,
    weight_image: float = 0.5,
) -> np.ndarray:
    p_sensor = np.asarray(p_sensor, dtype=np.float64)
    if p_image is None:
        return p_sensor
    p_image = np.asarray(p_image, dtype=np.float64)
    ws, wi = float(weight_sensor), float(weight_image)
    w = ws + wi
    if w <= 0:
        return p_sensor
    out = (ws * p_sensor + wi * p_image) / w
    s = out.sum()
    if s > 0:
        out /= s
    return out


def code_from_proba(p: np.ndarray) -> int:
    return int(np.argmax(p)) + 1

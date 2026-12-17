"""Shared input contract for training, single predictions and CSV uploads."""
import numpy as np
import pandas as pd

FEATURES = ["Area", "Perimeter", "Compactness", "Kernel.Length",
            "Kernel.Width", "Asymmetry.Coeff", "Kernel.Groove"]
NAMES = ["Kama", "Rosa", "Canadian"]


def measurements(frame):
    if frame.empty or len(frame) > 1000:
        raise ValueError("Provide between 1 and 1,000 rows.")
    if set(frame.columns) != set(FEATURES) or len(frame.columns) != 7:
        raise ValueError("Use exactly the seven columns in the example CSV.")
    x = frame[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float32")
    if not np.isfinite(x).all() or (x <= 0).any() or (x[:, 2] > 1).any():
        raise ValueError("Use positive, finite numbers and compactness at most 1.")
    return x


def predict(model, frame, limits):
    x = measurements(frame)
    outside = ((x < limits[0]) | (x > limits[1])).any(axis=1)
    if np.any(x > 1000):
        raise ValueError("Check the measurement units. Values above 1,000 are unsupported.")
    scores = model(x, training=False).numpy()
    result = frame[FEATURES].copy()
    result["Prediction"] = np.array(NAMES)[scores.argmax(axis=1)]
    result[NAMES] = scores
    result["Outside training range"] = outside
    return result

"""Guarded prediction on engineered polynomial features."""

import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import PolynomialFeatures

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONFIG = json.loads((ROOT / "config.json").read_text())


def normalize_inputs(inputs: np.ndarray) -> np.ndarray:
    """Scale annual clearance differences and pathway hazards to a fixed box."""
    values = np.asarray(inputs, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not values.size:
        raise ValueError("Expected rows of gap and rate")
    scaled = (values - [0, 0.05]) / [0.05, 0.03]
    if not np.isfinite(scaled).all() or (abs(scaled) > 1 + 1e-10).any():
        raise ValueError("Outside design. Refer to PDE solver.")
    return scaled


def build_features(inputs: np.ndarray, degree: int) -> np.ndarray:
    """Use one fixed order of monomials in training and deployment."""
    return PolynomialFeatures(degree, include_bias=False).fit_transform(normalize_inputs(inputs))


def check_output(values: np.ndarray) -> np.ndarray:
    """Reject nonphysical cumulative onset for this population and horizon."""
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1.424).any():
        raise ValueError("Invalid cumulative outflow")
    return values


def predict(inputs: np.ndarray) -> np.ndarray:
    """Apply the frozen ONNX head after domain and polynomial transforms."""
    import onnxruntime as runtime

    info = json.loads((RESULTS / "fit.json").read_text())
    features = build_features(inputs, info["degree"]).astype("float32")
    session = runtime.InferenceSession(str(RESULTS / "onset.onnx"), providers=["CPUExecutionProvider"])
    return check_output(session.run(None, {"features": features})[0].ravel())

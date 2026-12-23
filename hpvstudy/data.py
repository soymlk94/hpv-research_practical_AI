"""Validate, partition and label simulated outcomes."""

import numpy as np
import pandas as pd

from .inference import CONFIG, ROOT, check_output, normalize_inputs

FIELDS = ["gap_per_year", "rate_per_year"]


def load_endpoints() -> pd.DataFrame:
    """Reject an incomplete, duplicated, contaminated or physically invalid archive."""
    annual = pd.read_csv(ROOT / "data/annual.csv")
    expected = {
        (split, gap, rate)
        for split in ("train", "validation", "test")
        for gap in CONFIG[split]
        for rate in CONFIG["one_dose_rates"]
    }
    if set(annual[["split", *FIELDS]].itertuples(index=False, name=None)) != expected:
        raise ValueError("Unexpected scenarios or partitions")
    if annual.groupby("gap_per_year").split.nunique().max() != 1:
        raise ValueError("Leaked clearance setting")
    if not np.isfinite(annual.drop(columns="split").to_numpy()).all():
        raise ValueError("Nonfinite simulation")
    if annual.mass_error.abs().max() > 1e-9 or (annual.burden < 0).any():
        raise ValueError("Failed physical check")
    ordered = annual.sort_values([*FIELDS, "year"])
    years = np.tile(np.arange(CONFIG["years"] + 1), len(expected))
    if not np.array_equal(ordered.year.to_numpy(), years):
        raise ValueError("Missing or repeated snapshots")
    if (ordered.groupby(FIELDS).cancer.diff() < -1e-12).any():
        raise ValueError("Cancer outflow decreased")
    check_output(annual.cancer.to_numpy())
    endpoints = ordered.loc[ordered.year == CONFIG["years"]].copy()
    normalize_inputs(endpoints[FIELDS].to_numpy())
    return endpoints


def label_contrast(delta: float) -> str:
    """Classify a signed difference with an explicit numerical indifference band."""
    if abs(delta) <= CONFIG["tie"]:
        return "close"
    return "higher" if delta > 0 else "lower"


def compare_extremes(frame: pd.DataFrame, field: str) -> pd.DataFrame:
    """Contrast high versus low early one-dose rates at matched clearance."""
    wide = frame.pivot(index="gap_per_year", columns="rate_per_year", values=field)
    delta = wide.iloc[:, -1] - wide.iloc[:, 0]
    return pd.DataFrame({"delta": delta, "direction": delta.apply(label_contrast)})

"""Probe the frozen surface on a post-test reversal and a near tie."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import FIELDS, compare_extremes
from .generate import simulate_case
from .inference import RESULTS, ROOT, build_features


def run_stress(source: Path) -> None:
    """Run four new cases without refitting or changing the original test."""
    fit = json.loads((RESULTS / "fit.json").read_text())
    (ROOT / "data" / "runs").mkdir(exist_ok=True)
    records = []
    for gap in [-0.045, -0.025]:
        for rate in [0.02, 0.08]:
            simulate_case(("stress", gap, rate, str(source.resolve())))
            frame = pd.read_csv(ROOT / "data" / "runs" / f"stress_{gap}_{rate}.csv")
            records.append(frame.tail(1))
    data = pd.concat(records, ignore_index=True)
    features = build_features(data[FIELDS].to_numpy(), fit["degree"])
    data["surface"] = features @ fit["coefficients"] + fit["intercept"]
    data.to_csv(RESULTS / "stress.csv", index=False)
    actual = compare_extremes(data, "cancer")
    estimate = compare_extremes(data, "surface")
    print(actual.join(estimate, rsuffix="_estimated"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    run_stress(parser.parse_args().source)

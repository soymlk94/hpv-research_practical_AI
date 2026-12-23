"""Check the equal-clearance contrast under equal early spread shapes."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .inference import RESULTS


def check_symmetry(source: Path) -> None:
    """Remove the early kernel asymmetry while retaining the original initial profiles."""
    sys.path[:0] = [str(source / folder) for folder in ("shared", "las_time_scaled")]
    from hpv_las_time_scaled import TimeScaledLASModel
    from las_parameters import parameters

    rows = []
    for rate in [0.02, 0.08]:
        settings = replace(
            parameters,
            clearance=(0.125, 0.03, 0.125, 0.08, 0.04, 0.001),
            weibull_shapes=(1.6, 2.4, 1.6, 1.45, 1.7, 3.0),
            vaccination_portion_per_year=(rate, 0.05, 0.10 - rate, 0.05, 0.05),
        )
        _, density, summary = TimeScaledLASModel(settings).simulate(40, 1)
        residual = summary[:, [1, 3, 4, 18]].sum(axis=1) - 1 - summary[:, 5]
        if not np.isfinite(density).all() or density.min() < -1e-12 or not np.isfinite(summary).all():
            raise ValueError("Invalid control")
        np.testing.assert_allclose(residual, 0, atol=1e-9)
        rows.append({"rate_per_year": rate, "burden": summary[-1, 2], "cancer": summary[-1, 3]})
    output = pd.DataFrame(rows)
    np.testing.assert_allclose(output.cancer.diff().iloc[-1], 0, atol=1e-10)
    output.to_csv(RESULTS / "control.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    check_symmetry(parser.parse_args().source.resolve())

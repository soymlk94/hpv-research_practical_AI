"""Compare equal annual enrollment in distinct vaccination age windows."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .inference import RESULTS

# Indices refer to the lab solver's fixed cohort ordering.
WINDOWS = {
    "early_one": (0, 9, 12),
    "early_two": (2, 9, 12),
    "teen_two": (3, 12, 18),
    "adult_two": (4, 18, 27),
}
MASS_PER_YEAR = 0.002


def enroll(state: np.ndarray, model: Any, arm: str) -> None:
    """Move the same mass in each arm, preserving age and current severity."""
    if arm == "no_new":
        return
    group, youngest, upper = WINDOWS[arm]
    mask = (model.age >= youngest) & (model.age < upper)
    eligible = state[-1, mask, :]
    available = eligible.sum() * model.da * model.dx
    if available < MASS_PER_YEAR:
        raise ValueError("Insufficient eligible mass")
    transfer = eligible * (MASS_PER_YEAR / available)
    state[-1, mask, :] -= transfer
    state[group, mask, :] += transfer
    np.testing.assert_allclose(transfer.sum() * model.da * model.dx, MASS_PER_YEAR, atol=1e-13)


def simulate_arm(case: tuple[str, str, str]) -> pd.DataFrame:
    """Apply annual interventions externally, keeping the lab solver unchanged."""
    source, mode, arm = case
    sys.path[:0] = [str(Path(source) / folder) for folder in ("shared", "las_time_scaled")]
    from hpv_las_time_scaled import TimeScaledLASModel
    from las_parameters import parameters

    settings = replace(parameters, vaccination_portion_per_year=(0.0,) * 5)
    if mode == "matched":
        settings = replace(settings, clearance=(0.10,) * 5 + (0.001,), weibull_shapes=(1.6,) * 5 + (3.0,))
    model = TimeScaledLASModel(settings)
    state = model.initial_state()
    initial = state.sum() * model.da * model.dx
    totals = np.zeros(4)
    records = []
    for year in range(1, 41):
        enroll(state, model, arm)
        _, density, summary = model.simulate(1, 1, initial=state)
        state = density[-1].copy()
        totals += summary[-1, [3, 4, 5, 18]]
        cancer, aging, births, deaths = totals
        population, burden = summary[-1, 1:3]
        balance = abs(population + cancer + aging + deaths - initial - births)
        if not np.isfinite(state).all() or state.min() < -1e-12 or not np.isfinite(balance) or balance > 1e-9:
            raise ValueError(f"Invalid trajectory for {case}, year {year}")
        records.append(
            {
                "mode": mode,
                "arm": arm,
                "year": year,
                "cumulative_onset": cancer,
                "burden": burden,
                "mass_error": balance,
                "enrolled": year * MASS_PER_YEAR if arm != "no_new" else 0,
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    """Run two assumption sets plus a no-new-enrollment reference in each."""
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cases = [
        (str(args.source.resolve()), mode, arm)
        for mode in ("original", "matched")
        for arm in (*WINDOWS, "no_new")
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        frames = list(pool.map(simulate_arm, cases))
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(RESULTS / "timing.csv", index=False)
    print(data.loc[data.year == 40].to_string(index=False))


if __name__ == "__main__":
    main()

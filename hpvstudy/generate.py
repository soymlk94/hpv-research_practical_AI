"""Run independent time-scaled LAS simulations with checkpointing."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config.json").read_text())


def simulate_case(case: tuple[str, float, float, str]) -> None:
    """Keep the sum of early hazards and mean early clearance fixed."""
    split, gap, rate, source = case
    sys.path[:0] = [str(Path(source) / folder) for folder in ("shared", "las_time_scaled")]
    from hpv_las_time_scaled import TimeScaledLASModel
    from las_parameters import parameters

    output = ROOT / "data" / "runs" / f"{split}_{gap}_{rate}.csv"
    if output.exists():
        return
    settings = replace(
        parameters,
        n_x=CONFIG["disease_cells"],
        clearance=(0.125 + gap / 2, 0.03, 0.125 - gap / 2, 0.08, 0.04, 0.001),
        vaccination_portion_per_year=(rate, 0.05, 0.10 - rate, 0.05, 0.05),
    )
    start = perf_counter()
    times, density, rows = TimeScaledLASModel(settings).simulate(CONFIG["years"], 1)
    error = abs(rows[:, [1, 3, 4, 18]].sum(axis=1) - 1 - rows[:, 5])
    if (
        not np.isfinite(density).all()
        or density.min() < -1e-12
        or not np.isfinite(rows).all()
        or error.max() > 1e-9
        or (np.diff(rows[:, 3]) < -1e-12).any()
        or not np.array_equal(times, np.arange(CONFIG["years"] + 1))
    ):
        raise ValueError(f"Quarantine failed simulation {case}")
    frame = pd.DataFrame(
        {
            "split": split,
            "gap_per_year": gap,
            "rate_per_year": rate,
            "year": times,
            "burden": rows[:, 2],
            "cancer": rows[:, 3],
            "mass_error": error,
            "runtime_seconds": perf_counter() - start,
        }
    )
    frame.to_csv(output.with_suffix(".tmp"), index=False)
    output.with_suffix(".tmp").replace(output)
    print(output.name, flush=True)


def main() -> None:
    """Collect annual summaries without writing into the upstream repository."""
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Path to HPV/model_comparison")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    folder = ROOT / "data" / "runs"
    folder.mkdir(exist_ok=True)
    cases = [
        (split, gap, rate, str(args.source.resolve()))
        for split in ("train", "validation", "test")
        for gap in CONFIG[split]
        for rate in CONFIG["one_dose_rates"]
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(simulate_case, cases))
    frames = [pd.read_csv(folder / f"{split}_{gap}_{rate}.csv") for split, gap, rate, _ in cases]
    pd.concat(frames, ignore_index=True).to_csv(ROOT / "data/annual.csv", index=False)


if __name__ == "__main__":
    main()

"""Small, reproducible displays for the research notebook."""

import pandas as pd

from .inference import RESULTS, ROOT


def show_metrics() -> None:
    """Show all held-out errors at a precision suitable for the design."""
    records = pd.read_csv(RESULTS / "metrics.csv")
    records = records.loc[records.split == "test"].copy()
    for row in records.itertuples():
        print(
            f"{row.method:14}  MAE {row.mae:.7f}   max {row.worst:.7f}   "
            f"paired agreement {row.correct}/{row.pairs}"
        )


def show_trials() -> None:
    """Display validation errors for response surfaces and replicated networks."""
    surfaces = pd.read_csv(RESULTS / "surfaces.csv")
    neural = pd.read_csv(RESULTS / "neural.csv")
    print("Polynomial degree     Train MSE      Validation MAE")
    for row in surfaces.itertuples():
        print(f"{row.degree:>10}            {row.train_mse:.3g}       {row.mae:.7f}")
    print("\nNeural network validation MAE, mean ± SD across three seeds")
    for stage, group in neural.groupby("stage", sort=False):
        print(stage.replace("_", " ").capitalize())
        for (rate, width), values in group.groupby(["learning_rate", "width"]):
            print(f"Step {rate:.3f}   width {width:2}   {values.mae.mean():.7f} ± {values.mae.std():.7f}")


def show_audit() -> None:
    """Summarize the data audit without rerunning the solver."""
    annual = pd.read_csv(ROOT / "data/annual.csv")
    endpoints = annual.loc[annual.year == 40]
    print(
        f"{len(annual):,} snapshots | {len(endpoints)} scenarios | max balance error {annual.mass_error.max():.2e}"
    )
    print("Split sizes in scenarios:", endpoints.split.value_counts().to_dict())
    print("Annual one-dose rates:", sorted(endpoints.rate_per_year.drop_duplicates().to_list()))


def show_plot(filename: str) -> None:
    """Display the saved plot inline without retraining."""
    from IPython.display import Image, display

    display(Image(filename=str(RESULTS / filename), width=840))


def show_followup() -> None:
    """Report new, deliberately selected stress cases and the symmetry control."""
    from .data import compare_extremes

    stress = pd.read_csv(RESULTS / "stress.csv")
    control = pd.read_csv(RESULTS / "control.csv")
    pairs = compare_extremes(stress, "cancer").join(compare_extremes(stress, "surface"), rsuffix="_model")
    print("Gap per year    Solver change     Estimated change    Solver / estimate")
    for row in pairs.itertuples():
        print(
            f"{row.Index:+.3f}          {row.delta:+.7f}        {row.delta_model:+.7f}"
            f"          {row.direction} / {row.direction_model}"
        )
    print(f"Matched-shape control at zero gap, onset difference {control.cancer.diff().iloc[-1]:.2e}")


def show_replication() -> None:
    """Read measured PyTorch results only after the independent checks succeed."""
    import json

    record = RESULTS / "torch_surface.json"
    parity = RESULTS / "challenger_check.json"
    if not record.exists() or not parity.exists():
        print("PyTorch replication pending. The neural trials above used scikit-learn.")
        return
    result = json.loads(record.read_text())
    verified = json.loads(parity.read_text())
    print(
        f"PyTorch least squares, {result['rows']} scenarios. "
        f"Maximum difference from original fit {result['maximum_difference']:.3g}"
    )
    print(f"Neural ONNX validation difference {verified['maximum_difference']:.3g}")
    trials = pd.read_csv(RESULTS / "torch_trials.csv")
    widths = trials.loc[trials.stage == "widths"]
    print("PyTorch validation MAE by width, mean ± SD across seeds")
    for width, group in widths.groupby("width"):
        print(
            f"Width {width:2}   step {group.learning_rate.iloc[0]:.3f}   "
            f"{group.mae.mean():.7f} ± {group.mae.std():.7f}"
        )


def show_local_steps() -> None:
    """Compare adjacent hazard changes within each of the held-out scenarios."""
    import numpy as np

    from .inference import CONFIG

    data = pd.read_csv(RESULTS / "predictions.csv")
    print("Clearance gap per year     Close steps / 4     Surrogate agreements / 4")
    for gap, frame in data.loc[data.split == "test"].groupby("gap_per_year"):
        ordered = frame.sort_values("rate_per_year")
        changes = np.diff(ordered[["cancer", "surface"]].to_numpy(), axis=0)
        classes = np.where(abs(changes) <= CONFIG["tie"], 0, np.sign(changes))
        close = int((classes[:, 0] == 0).sum())
        matched = int((classes[:, 0] == classes[:, 1]).sum())
        print(f"{gap:+.3f}                     {close}/4                 {matched}/4")

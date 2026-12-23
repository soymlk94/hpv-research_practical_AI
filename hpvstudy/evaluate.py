"""Assess a frozen model against simple reference predictions."""

import json

import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from .data import FIELDS, compare_extremes, load_endpoints
from .inference import CONFIG, RESULTS, build_features, check_output
from .train import score


def evaluate() -> None:
    """Measure off-grid error and agreement on paired pathway decisions."""
    fit = json.loads((RESULTS / "fit.json").read_text())
    table = load_endpoints()
    training = table.loc[table.split == "train"]
    grid = training.pivot(index=FIELDS[0], columns=FIELDS[1], values="cancer")
    interpolate = RegularGridInterpolator((grid.index, grid.columns), grid.to_numpy())
    design = table[FIELDS].to_numpy()
    table["surface"] = check_output(
        build_features(design, fit["degree"]) @ fit["coefficients"] + fit["intercept"]
    )
    table["interpolation"] = interpolate(design)
    table["constant"] = fit["constant"]
    contrasts = compare_extremes(table, "cancer").add_prefix("reference_")
    for field in ["burden", "surface", "interpolation", "constant"]:
        contrasts = contrasts.join(compare_extremes(table, field).add_prefix(field + "_"))
    contrasts["split"] = table.groupby(FIELDS[0]).split.first()
    contrasts.to_csv(RESULTS / "contrasts.csv")
    table.to_csv(RESULTS / "predictions.csv", index=False)
    metrics = []
    for split in ["validation", "test"]:
        subset = table.loc[table.split == split]
        pairs = contrasts.loc[contrasts.split == split]
        for field in ["constant", "interpolation", "surface"]:
            correct = pairs.reference_direction == pairs[field + "_direction"]
            metrics.append(
                dict(
                    split=split,
                    method=field,
                    correct=int(correct.sum()),
                    pairs=len(pairs),
                    **score(subset.cancer.to_numpy(), subset[field].to_numpy()),
                )
            )
    report = pd.DataFrame(metrics)
    report["meets_goal"] = (report.mae <= CONFIG["mae_goal"]) & (report.correct == report.pairs)
    report.to_csv(RESULTS / "metrics.csv", index=False)


if __name__ == "__main__":
    evaluate()

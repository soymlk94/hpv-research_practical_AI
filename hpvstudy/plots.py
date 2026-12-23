"""Render the design audit and paired sensitivity analysis."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import load_endpoints
from .inference import CONFIG, RESULTS

TEAL = "#006b67"
RUST = "#ab4022"
INK = "#193551"


def plot_design() -> None:
    """Inspect deterministic training labels before fitting."""
    data = load_endpoints()
    training = data.loc[data.split == "train"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for axis, field, title in zip(axes, ["cancer", "burden"], ["Cumulative onset", "Remaining burden"]):
        for rate, group in training.groupby("rate_per_year"):
            axis.plot(group.gap_per_year, group[field], marker="o", markersize=4, label=f"{rate:.3f}")
        axis.set(title=title, xlabel="Clearance difference (per year)", ylabel="Model units at year 40")
        axis.ticklabel_format(axis="y", useOffset=False)
        axis.spines[["right", "top"]].set_visible(False)
    axes[1].legend(
        title="One-dose rate\n(per year)", loc="center left", bbox_to_anchor=(1, 0.5), frameon=False
    )
    figure.suptitle("Training scenarios by early vaccination pathway", fontsize=15, color=INK)
    figure.savefig(RESULTS / "design.png", dpi=155)
    plt.close(figure)


def plot_results() -> None:
    """Compare matched outcomes and show every held-out prediction error."""
    pairs = pd.read_csv(RESULTS / "contrasts.csv")
    test = pd.read_csv(RESULTS / "predictions.csv").query("split == 'test'")
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained")
    left, right = axes
    left.axhspan(-CONFIG["tie"], CONFIG["tie"], color="#e2ebf1", label="Onset tie band")
    left.axhline(0, color=INK, linewidth=0.7)
    for column, label, color, marker in [
        ("reference_delta", "Cumulative onset", TEAL, "o"),
        ("burden_delta", "Remaining burden", RUST, "s"),
    ]:
        left.plot(pairs.gap_per_year, pairs[column], marker=marker, markersize=4, color=color, label=label)
    left.set(
        title="Effect of reallocating early doses",
        xlabel="Clearance difference (per year)",
        ylabel="High minus low one-dose rate (model units)",
    )
    left.legend(frameon=False, fontsize=9)
    for method, label, color, marker in [
        ("surface", "Polynomial", TEAL, "o"),
        ("interpolation", "Interpolation", RUST, "s"),
    ]:
        right.scatter(
            np.arange(len(test)),
            1e6 * (test[method] - test.cancer),
            label=label,
            color=color,
            marker=marker,
            s=26,
        )
    right.axhline(0, color=INK, linewidth=0.7)
    for border in [4.5, 9.5]:
        right.axvline(border, color="#ced9df", lw=1)
    right.set_xticks([2, 7, 12], [f"{gap:+.3f}" for gap in sorted(test.gap_per_year.unique())])
    right.set(
        title="Error across 15 unseen scenarios",
        xlabel="Held-out clearance difference (per year)",
        ylabel="Prediction minus solver (millionths of a unit)",
    )
    right.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(RESULTS / "results.png", dpi=155)
    plt.close(figure)

"""Summarize the direct comparison without using the early-only surrogate."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .inference import RESULTS

LABELS = {
    "early_one": "One dose at 9–11",
    "early_two": "Two doses at 9–11",
    "teen_two": "Two doses at 12–17",
    "adult_two": "Two doses at 18–26",
}


def get_curves(mode: str) -> pd.DataFrame:
    """Return cumulative onset differences relative to no new enrollment."""
    data = pd.read_csv(RESULTS / "timing.csv")
    wide = data.loc[data["mode"] == mode].pivot(index="year", columns="arm", values="cumulative_onset")
    return wide[list(LABELS)].rsub(wide.no_new, axis=0)


def show_timing() -> None:
    """Display results in initial population units for each reference."""
    for mode in ["original", "matched"]:
        curves = get_curves(mode)
        print(f"{mode.capitalize()} settings · reduction relative to no new enrollment")
        print("Pathway                 Year 10     Year 20     Year 30     Year 40")
        for arm, label in LABELS.items():
            values = curves.loc[[10, 20, 30, 40], arm].to_numpy()
            print(f"{label:22}" + "".join(f"{value:12.6f}" for value in values))
        print()


def plot_timing() -> None:
    """Plot the benefit difference, aligned to each later two-dose pathway."""
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), layout="constrained", sharey=True)
    for axis, mode, title in zip(axes, ["original", "matched"], ["Lab coefficients", "Matched coefficients"]):
        curves = get_curves(mode)
        axis.axhline(0, color="#64748b", linewidth=0.9)
        for arm, color, style in [("teen_two", "#006962", "-"), ("adult_two", "#a03e24", "--")]:
            delta = curves.early_one - curves[arm]
            axis.plot(
                np.arange(41),
                np.r_[0, delta.to_numpy()] * 1000,
                label=LABELS[arm],
                linewidth=2.3,
                color=color,
                linestyle=style,
            )
        axis.set(title=title, xlabel="Elapsed years", xlim=(0, 40))
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Later minus early onset per 1,000 initial units")
    axes[0].legend(frameon=False, fontsize=9)
    figure.suptitle("Cumulative onset compared with one dose at ages 9–11", color="#193551", fontsize=14)
    figure.savefig(RESULTS / "timing.png", dpi=155)
    plt.close(figure)


if __name__ == "__main__":
    show_timing()
    plot_timing()

"""Draw the MAE comparison from a completed benchmark report."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from wine_transfer import ROOT, STYLES


def main():
    results = json.loads((ROOT / "results/transfer.json").read_text("utf-8"))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    markers = [("o", "#006662"), ("D", "#b24427")]
    methods = ["ridge", "forest", "boost"]
    legend = [Line2D([], [], color=color, marker=marker, linestyle="none", label=label)
              for (marker, color), label in zip(markers, ["Same-style training", "Other-style training"])]
    legend.append(Line2D([], [], color="#555555", linestyle="--", label="Training median"))
    for target, axis in zip(STYLES, axes):
        other = next(style for style in STYLES if style != target)
        metrics = results["target_style"][target]["metrics"]
        for y, method in enumerate(methods):
            pair = [metrics[f"{source}_{method}"]["mae"] for source in (target, other)]
            axis.plot(pair, [y, y], color="#a9b6b3", linewidth=2, zorder=1)
            for x, (marker, color) in zip(pair, markers):
                axis.plot(x, y, marker, color=color, markersize=8, zorder=2)
        axis.axvline(metrics[f"{other}_median"]["mae"], color="#555555", linestyle="--")
        axis.set_title(f"Test on {target} wines", loc="left", fontweight="bold", fontsize=13)
        axis.set_yticks(range(len(methods)), ["Ridge", "Forest", "Boosting"])
        axis.set_ylim(2.7, -0.7)
        axis.set_xlim(0.45, 0.95)
        axis.xaxis.set_major_locator(MultipleLocator(0.1))
        axis.set_xlabel("Mean absolute error (score points)")
        axis.grid(axis="x", color="#e5ebe9")
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[1].legend(handles=legend, loc="lower right", bbox_to_anchor=(1.0, 1.12),
                   frameon=False, ncol=3, fontsize=9)
    figure.savefig(ROOT / "results/style-transfer.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()

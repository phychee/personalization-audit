"""Figure: test accuracy of each audited method, against the two references.

Reads:   results/accuracy.csv (subset "all")
Writes:  paper/figures/accuracy.{pdf,png}
Per dataset: each method's accuracy with its user-bootstrap 95% CI. Shared BT (no user
information) is the dashed line with its CI as a band: the gain is the distance above it.
On PRISM the profile-only reference (survey answers in the prompt) is the dotted line.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from _common import (
    DATASETS,
    FIGURES,
    METHODS,
    MUTED,
    RESULTS,
    errorbar,
    method_legend,
    panels,
    read,
    save,
)

SHARED = {"color": MUTED, "linestyle": "--", "linewidth": 1.2}
PROFILE = {"color": MUTED, "linestyle": ":", "linewidth": 1.4}


def main(results: Path = RESULTS, out: Path = FIGURES) -> None:
    """Draw the accuracy figure from results/accuracy.csv."""
    acc = read("accuracy", results)
    if acc.empty:
        print("[zaudit] accuracy figure: no accuracy.csv yet")
        return
    acc = acc[acc.subset == "all"]
    fig, axes = panels(acc.dataset)
    for dataset, ax in axes.items():
        d = acc[acc.dataset == dataset].set_index("method")
        if "shared_bt" in d.index:
            ax.axhspan(d.loc["shared_bt"].lo, d.loc["shared_bt"].hi, color=MUTED, alpha=0.12, linewidth=0)
            ax.axhline(d.loc["shared_bt"].acc, **SHARED)
        if "profile" in d.index:
            ax.axhline(d.loc["profile"].acc, **PROFILE)
        methods = [m for m in METHODS if m in d.index]
        for i, m in enumerate(methods):
            errorbar(ax, i, d.loc[m].acc, d.loc[m].lo, d.loc[m].hi, m, horizontal=False)
        ax.set_xticks(range(len(methods)), [METHODS[m] for m in methods], rotation=20)
        ax.set_xlim(-0.6, len(methods) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.set_title(DATASETS[dataset], loc="left", fontsize=10)
    next(iter(axes.values())).set_ylabel("Test accuracy")
    extra = [plt.Line2D([], [], label="Shared BT (band: 95% CI)", **SHARED)]
    if "profile" in set(acc.method):
        extra.append(plt.Line2D([], [], label="Profile only", **PROFILE))
    method_legend(fig, acc.method, extra)
    save(fig, "accuracy", out)


if __name__ == "__main__":
    main()

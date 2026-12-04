"""Figure (appendix): use versus memorization on UF-P2, in the style of P-TTT's Fig. 2.

Reads:   results/resample_shares.csv, results/train_accuracy.csv
Writes:  paper/figures/memorization.{pdf,png}
(a) Flips under the type swap per method; dashed line: a perfect history reader
(`flip_full_use`). (b, c) Training versus test accuracy on disagree and agree pairs.
Every disagree target appears in training once per type with opposite labels, so only a
model that reads the user can beat 50% there, even on its own training users. A high
training bar over a low test bar is memorization; two low bars mean the user is never used.
Includes the type oracle and axes next to the audited methods. Whiskers: user-bootstrap 95% CI.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _common import FIGURES, GRID, INK, MUTED, RESULTS, read, save

DATASET = "uf_p2"
LABELS = {"shared_bt": "Shared BT", "icl": "ICL", "plus_untrained": "PLUS-u.", "vpl": "VPL",
          "axes": "axes", "type_oracle": "Type\noracle"}
TRAIN, TEST = "#a9c4e4", "#1f5fa8"


def bars(ax, x, values, lo, hi, color, width):
    """Bars with CI whiskers and their values printed above."""
    ax.bar(x, values, width, color=color, zorder=2)
    ax.errorbar(x, values, yerr=[np.maximum(0, values - lo), np.maximum(0, hi - values)],
                fmt="none", ecolor=INK, elinewidth=0.8, zorder=3)
    for xi, v, h in zip(x, values, hi):
        ax.annotate(f"{v:.1f}", (xi, h), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6, color=INK)


def style(ax, methods, title):
    """Method labels on the x axis, no vertical grid, and a left-aligned title."""
    ax.set_xticks(range(len(methods)), [LABELS[m] for m in methods], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, loc="left", fontsize=10)


def main(results: Path = RESULTS, out: Path = FIGURES) -> None:
    """Draw the use-vs-memorization figure from the resample and training-accuracy tables."""
    shares, train = read("resample_shares", results), read("train_accuracy", results)
    if shares.empty or train.empty or DATASET not in set(train.dataset):
        print("[zaudit] memorization figure: no UF-P2 training accuracy yet")
        return
    fig, (flips, *accs) = plt.subplots(1, 3, figsize=(12.5, 3.0), gridspec_kw={"width_ratios": [4.5, 6.5, 6.5]})

    # (a) flips: a method uses the type only if swapping it changes predictions
    s = shares[(shares.dataset == DATASET) & (shares.family == "type")].set_index("method")
    methods = [m for m in LABELS if m in s.index]
    d = s.loc[methods]
    bars(flips, np.arange(len(methods)), 100 * d.flip_change.to_numpy(), 100 * d.flip_lo.to_numpy(),
         100 * d.flip_hi.to_numpy(), TEST, 0.6)
    full = 100 * d.flip_full_use.max() if "flip_full_use" in d else np.nan
    if np.isfinite(full):
        flips.axhline(full, color=INK, linestyle=(0, (4, 2)), linewidth=1.1, zorder=1)
        flips.annotate(f"perfect use from a history ({full:.0f}%)", (0, full), xycoords=("axes fraction", "data"),
                       xytext=(2, 2), textcoords="offset points", fontsize=7, color=INK)
    flips.set_ylim(0, 1.25 * np.nanmax([full, *(100 * d.flip_hi), 1.0]))
    flips.set_ylabel("Predictions flipped (%)")
    style(flips, methods, "(a) Flips under the type swap")

    # (b, c) training next to test accuracy: memorization is a gap, non-use is two bars at chance
    t = train[train.dataset == DATASET]
    for ax, subset, title in zip(accs, ("disagree", "agree"), ("(b) Disagree pairs", "(c) Agree pairs")):
        d = t[t.subset == subset].set_index("method")
        methods = [m for m in LABELS if m in d.index]
        d, x = d.loc[methods], np.arange(len(methods))
        bars(ax, x - 0.2, 100 * d.acc_train.to_numpy(), 100 * d.train_lo.to_numpy(), 100 * d.train_hi.to_numpy(),
             TRAIN, 0.38)
        bars(ax, x + 0.2, 100 * d.acc_test.to_numpy(), 100 * d.test_lo.to_numpy(), 100 * d.test_hi.to_numpy(),
             TEST, 0.38)
        ax.axhline(50, color=MUTED, linestyle=":", linewidth=1, zorder=1)
        ax.set_ylim(40, 105)
        style(ax, methods, title)
    accs[0].set_ylabel("Accuracy (%)")
    for ax in (flips, *accs):
        ax.spines["left"].set_color(GRID)
    fig.tight_layout()
    handles = [plt.Rectangle((0, 0), 1, 1, color=TRAIN, label="Training users"),
               plt.Rectangle((0, 0), 1, 1, color=TEST, label="Test users"),
               plt.Line2D([], [], color=MUTED, linestyle=":", label="Chance")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.62, 0.0))
    save(fig, "memorization", out)


if __name__ == "__main__":
    main()

"""Figure for "What does the reward model use?" (paper Sec. 3.3). Accuracy change when each
family is swapped for another user's, and when the user is swapped for a lookalike.

Reads:   results/resample_shares.csv, results/residual.csv
Writes:  paper/figures/accuracy_change.{pdf,png}
Family rows: resampled minus control arm, in points (0 = the model does not use the family;
Pets, where the type decides every label, shows the full drop). Lookalike row: a user who
matches every family at once, minus the user's own information: what no named family explains.
Rows overlap (a family is measured with its proxies), so they are not summed. Whiskers:
user-bootstrap 95% CI. This is that section's headline (docs/DECISIONS.md, Methods); gain shares
stay in resample_shares.csv, undefined where the gain is under 0.5 points.
"""
from pathlib import Path

import pandas as pd
from _common import (
    DATASETS,
    FAMILIES,
    FIGURES,
    GRID,
    METHODS,
    MUTED,
    RESULTS,
    dot_rows,
    method_legend,
    panels,
    read,
    save,
)

LABELS = {**FAMILIES, "lookalike": "Lookalike"}


def main(results: Path = RESULTS, out: Path = FIGURES) -> None:
    """Draw the accuracy-change figure from the resample and residual tables."""
    shares, residual = read("resample_shares", results), read("residual", results)
    if shares.empty:
        print("[zaudit] accuracy change figure: no resample_shares.csv yet")
        return
    rows = pd.concat([shares.assign(row=shares.family), residual.assign(row="lookalike")], ignore_index=True)
    rows = rows[rows.method.isin(METHODS)]  # the profile reference is not an audited method
    rows = rows.assign(value=100 * rows.change, lo=100 * rows.change_lo, hi=100 * rows.change_hi)
    fig, axes = panels(rows.dataset, height=2.4)
    for dataset, ax in axes.items():
        d = rows[rows.dataset == dataset]
        order = [f for f in FAMILIES if f in set(d.row)] + (["lookalike"] if "lookalike" in set(d.row) else [])
        dot_rows(ax, d, order, LABELS, "value")
        if "lookalike" in order:
            ax.axhline(len(order) - 1.5, color=GRID, linewidth=1)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title(DATASETS[dataset], loc="left", fontsize=10)
        ax.set_xlabel("Accuracy change (points)")
    method_legend(fig, rows.method)
    save(fig, "accuracy_change", out)


if __name__ == "__main__":
    main()

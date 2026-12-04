"""Figure for "What does the reward model use?" (paper Sec. 3.3): how many predictions each
family moves. Share of test pairs whose preferred response changes when the family is swapped
for another user's, beyond what any swap changes.

Reads:   results/resample_shares.csv
Writes:  paper/figures/flips.{pdf,png}
Value: flips in the resampled arm minus flips in the control arm, in % of pairs. It separates
a model that ignores a family (no flips) from one that reads it to no net benefit (flips with
no accuracy change). Where users have two types (Pets, UF-P2), the dashed line marks a model
that reads the type perfectly from the history (`flip_full_use`, make_tables.full_use_flips):
it flips every pair the types disagree on whenever the donor has the other type, except
where both types share a history. PRISM has no such reference. Every panel shares the
x-axis. Whiskers: user-bootstrap 95% CI.
"""
from pathlib import Path

from _common import (
    DATASETS,
    FAMILIES,
    FIGURES,
    INK,
    METHODS,
    MUTED,
    RESULTS,
    dot_rows,
    method_legend,
    panels,
    read,
    save,
)


def full_use(rows) -> dict[str, float]:
    """dataset -> % of pairs a perfect history reader flips (the same for every audited method)."""
    if "flip_full_use" not in rows:
        return {}
    return (100 * rows.dropna(subset=["flip_full_use"]).groupby("dataset").flip_full_use.max()).to_dict()


def main(results: Path = RESULTS, out: Path = FIGURES) -> None:
    """Draw the flips figure from results/resample_shares.csv."""
    shares = read("resample_shares", results)
    if shares.empty or "flip_change" not in shares:
        print("[zaudit] flips figure: no flip columns in resample_shares.csv yet")
        return
    rows = shares[shares.method.isin(METHODS)]
    rows = rows.assign(row=rows.family, value=100 * rows.flip_change, lo=100 * rows.flip_lo, hi=100 * rows.flip_hi)
    full = full_use(rows)
    right = max([*full.values(), *rows.hi.dropna(), *rows.value.dropna(), 1.0]) * 1.05
    fig, axes = panels(rows.dataset, height=2.4)
    for dataset, ax in axes.items():
        d = rows[rows.dataset == dataset]
        dot_rows(ax, d, [f for f in FAMILIES if f in set(d.row)], FAMILIES, "value")
        ax.axvline(0, color=MUTED, linewidth=0.8)
        if dataset in full:
            # drawn over the grid, labelled inside the panel's top edge, on the side with room
            x, left = full[dataset], full[dataset] > right / 2
            ax.axvline(x, color=INK, linestyle=(0, (4, 2)), linewidth=1.3, zorder=1)
            ax.annotate(f"perfect use ({x:.0f}%)", (x, 1), xycoords=("data", "axes fraction"),
                        ha="right" if left else "left", va="top", color=INK, fontsize=8,
                        xytext=(-3 if left else 3, -2), textcoords="offset points")
        ax.set_title(DATASETS[dataset], loc="left", fontsize=10)
        ax.set_xlabel("Predictions flipped (% of pairs)")
    for ax in axes.values():
        ax.set_xlim(-0.02 * right, right)
    method_legend(fig, rows.method)
    save(fig, "flips", out)


if __name__ == "__main__":
    main()

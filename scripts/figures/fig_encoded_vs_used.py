"""Figure: encoded vs used. One panel per method, one point per (dataset, family): probe
selectivity against the predictions a resample swap of that family flips.

Reads:   results/probes.csv, results/resample_shares.csv
Writes:  paper/figures/encoded_vs_used.{pdf,png}
The corners map to the diagnosis table (paper Sec. 4.6): right and low = encoded but unused (improve how the
reward model reads z); right and high = drives personalization; left = not encoded. Corner
labels are reading aids, not thresholds: no cutoff was pre-registered. Whiskers: 95% CIs
(t over seeds for selectivity, user bootstrap for flips). Flips, not gain share: the share is
undefined where the gain is under 0.5 points, which is every PRISM family (docs/DECISIONS.md, Methods).
Unnamed points: PRISM families with selectivity under 0.2.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from _common import DATASETS, FAMILIES, FIGURES, METHODS, MUTED, RESULTS, errorbar, read, save

CORNERS = (((0.98, 0.2), "right", "bottom", "encoded, unused"),
           ((0.98, 0.85), "right", "top", "encoded and used"),
           ((0.02, 0.2), "left", "bottom", "not encoded"))
LABEL_MIN_SELECTIVITY = 0.2  # PRISM families below this crowd the origin: drawn, not named


def label(dataset: str, family: str) -> str:
    """PRISM families by name; the single-family datasets by dataset."""
    return FAMILIES.get(family, family) if dataset == "prism" else f"{DATASETS[dataset]} type"


def main(results: Path = RESULTS, out: Path = FIGURES) -> None:
    """Draw the encoded-vs-used figure from the probe and resample tables."""
    probes, shares = read("probes", results), read("resample_shares", results)
    if probes.empty or shares.empty:
        print("[zaudit] encoded-vs-used figure: needs probes.csv and resample_shares.csv")
        return
    keys = ["dataset", "method", "family"]
    both = probes[[*keys, "selectivity", "lo", "hi"]].merge(
        shares[[*keys, "flip_change", "flip_lo", "flip_hi"]], on=keys)
    methods = [m for m in METHODS if m in set(both.method)]
    if not methods:
        print("[zaudit] encoded-vs-used figure: no (method, family) has both a probe and flips")
        return
    fig, axes = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 3.0), squeeze=False,
                             sharex=True, sharey=True)
    for method, ax in zip(methods, axes[0]):
        for r in both[both.method == method].itertuples():
            used, used_lo, used_hi = 100 * r.flip_change, 100 * r.flip_lo, 100 * r.flip_hi
            errorbar(ax, r.selectivity, used, r.lo, r.hi, method)
            errorbar(ax, r.selectivity, used, used_lo, used_hi, method, horizontal=False)
            if r.dataset == "prism" and r.selectivity < LABEL_MIN_SELECTIVITY:
                continue
            ax.annotate(label(r.dataset, r.family), (r.selectivity, used),
                        xytext=(5, 3), textcoords="offset points", fontsize=7, color=MUTED)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        for xy, ha, va, text in CORNERS:
            ax.text(*xy, text, transform=ax.transAxes, ha=ha, va=va, fontsize=7, color=MUTED, style="italic")
        ax.set_title(METHODS[method], loc="left", fontsize=10)
        ax.set_xlabel("Encoded: probe selectivity")
    axes[0][0].set_ylabel("Used: predictions flipped (%)")
    fig.tight_layout()
    save(fig, "encoded_vs_used", out)


if __name__ == "__main__":
    main()

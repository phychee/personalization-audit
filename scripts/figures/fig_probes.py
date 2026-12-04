"""Figure for "What does z encode?" (paper Sec. 3.2): Probe selectivity per family and method.

Reads:   results/probes.csv
Writes:  paper/figures/probes.{pdf,png}
Selectivity = probe score minus the shuffled-label control, so 0 means nothing decodable.
Whiskers: 95% t-interval over seeds (none with one seed).
"""
from pathlib import Path

from _common import (
    DATASETS,
    FAMILIES,
    FIGURES,
    METHODS,
    MUTED,
    RESULTS,
    dot_rows,
    method_legend,
    panels,
    read,
    save,
)


def main(results: Path = RESULTS, out: Path = FIGURES) -> None:
    """Draw the probe-selectivity figure from results/probes.csv."""
    probes = read("probes", results)
    if probes.empty:
        print("[zaudit] probes figure: no probes.csv yet")
        return
    probes = probes[probes.method.isin(METHODS)]
    probes = probes.assign(row=probes.family)
    fig, axes = panels(probes.dataset, height=2.4)
    for dataset, ax in axes.items():
        d = probes[probes.dataset == dataset]
        dot_rows(ax, d, [f for f in FAMILIES if f in set(d.family)], FAMILIES, "selectivity")
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_title(DATASETS[dataset], loc="left", fontsize=10)
        ax.set_xlabel("Probe selectivity")
    method_legend(fig, probes.method)
    save(fig, "probes", out)


if __name__ == "__main__":
    main()

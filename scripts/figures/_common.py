"""What every figure script shares: labels, colors, the dot-row plot, saving.

Colors: the first three slots of a CVD-validated categorical palette (all pairs pass in
light mode). Aqua is under 3:1 contrast on white, so every method also has its own marker
and a legend entry: identity never rests on color alone.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS, FIGURES, TABLES = ROOT / "results", ROOT / "paper/figures", ROOT / "paper/tables"

DATASETS = {"pets": "Pets", "uf_p2": "UF-P2", "prism": "PRISM"}
METHODS = {"icl": "ICL", "plus_untrained": "PLUS-untrained", "vpl": "VPL"}  # audited, in this order
COLOR = {"icl": "#2a78d6", "plus_untrained": "#eb6834", "vpl": "#1baf7a"}
MARKER = {"icl": "o", "plus_untrained": "s", "vpl": "^"}
FAMILIES = {"type": "User type", "gender": "Gender", "age_group": "Age group", "region": "Region",
            "stated_preferences": "Stated prefs.", "topic": "Topic"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def read(name: str, results: Path) -> pd.DataFrame:
    """results/<name>.csv, or an empty frame if make_tables has not written it yet."""
    path = results / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def panels(datasets, width: float = 3.0, height: float = 2.6):
    """One panel per dataset present, in the paper's order."""
    names = [d for d in DATASETS if d in set(datasets)]
    fig, axes = plt.subplots(1, len(names), figsize=(width * len(names), height), squeeze=False)
    return fig, dict(zip(names, axes[0]))


def errorbar(ax, x, y, lo, hi, method, horizontal=True, **kw):
    """One estimate with its 95% CI; a missing CI (one seed) draws the point alone."""
    v = x if horizontal else y
    err = [[max(0, v - lo)], [max(0, hi - v)]] if np.isfinite(lo) and np.isfinite(hi) else None
    ax.errorbar(x, y, **({"xerr": err} if horizontal else {"yerr": err}), fmt=MARKER[method],
                color=COLOR[method], markersize=6, elinewidth=1.2, capsize=0, **kw)


def dot_rows(ax, df: pd.DataFrame, rows: list[str], labels: dict[str, str], value: str) -> None:
    """Rows top to bottom, one dot + CI per method, methods offset within a row."""
    offset = dict(zip(METHODS, (-0.22, 0.0, 0.22)))
    for i, row in enumerate(rows):
        for r in df[df.row == row].itertuples():
            errorbar(ax, getattr(r, value), i + offset[r.method], r.lo, r.hi, r.method)
    ax.set_yticks(range(len(rows)), [labels.get(r, r) for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)


def method_legend(fig, methods, extra=()) -> None:
    """Legend for the methods drawn (and any `extra` handles), below the panels."""
    handles = [plt.Line2D([], [], marker=MARKER[m], color=COLOR[m], linestyle="", markersize=6,
                          label=METHODS[m]) for m in METHODS if m in set(methods)] + list(extra)
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0))


def save(fig, name: str, out: Path) -> None:
    """Save `fig` as PDF and PNG under `out`, then close it."""
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"[zaudit] wrote {out / name}.pdf")

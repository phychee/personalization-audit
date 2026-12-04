## Source

| Path | What it is |
|---|---|
| `main.tex` | The paper. Main text, then Appendices A-G |
| `references.bib` | Every cited work |
| `neurips_2026.sty` | Official NeurIPS 2026 style file |
| `tables/*.tex` | One file per table (float, caption, label), each `\input` by `main.tex` |
| `tables/generated/*.tex` | Table bodies written by `scripts/figures/tab_*.py` |
| `figures/*.pdf` | Written by `scripts/figures/fig_*.py` |

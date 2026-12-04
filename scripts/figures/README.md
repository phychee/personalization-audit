One script per paper figure/table: `fig_<name>.py` writes `paper/figures/<name>.{pdf,png}`,
`tab_<name>.py` writes the table body to `paper/tables/generated/<name>.tex`. Each reads only `results/*.csv` and skips
quietly if `make_tables.py` has not written its input yet. `_common.py` holds the shared
labels, colors and plot helpers. `make figures` runs them all. Never put numbers in the paper by hand.

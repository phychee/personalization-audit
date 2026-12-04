"""Figure and table scripts on fixture results: each writes its files, or nothing without input."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/figures"))
import fig_accuracy
import fig_accuracy_change
import fig_encoded_vs_used
import fig_flips
import fig_memorization
import fig_probes
import tab_planted
import tab_reproduction

FAMILIES = {"pets": ["type"], "prism": ["gender", "stated_preferences"]}
METHODS = ["icl", "plus_untrained", "vpl"]


@pytest.fixture
def results(tmp_path):
    out = tmp_path / "results"
    out.mkdir()
    acc = [{"dataset": d, "method": m, "subset": s, "n_seeds": 1, "n_pairs": n, "acc": 0.6, "lo": 0.55, "hi": 0.65}
           for d in FAMILIES for m in ["shared_bt", *METHODS] for s, n in (("all", 200), ("disagree", 100))]
    acc.append({"dataset": "prism", "method": "profile", "subset": "all", "n_seeds": 1, "n_pairs": 200,
                "acc": 0.62, "lo": 0.6, "hi": 0.64})
    pd.DataFrame(acc).to_csv(out / "accuracy.csv", index=False)
    rows = [{"dataset": d, "method": m, "family": f} for d, fs in FAMILIES.items() for m in METHODS for f in fs]
    # one seed: no CI on selectivity
    pd.DataFrame(rows).assign(selectivity=0.3, lo=float("nan"), hi=float("nan")).to_csv(out / "probes.csv", index=False)
    pd.DataFrame(rows).assign(gain_share=0.5, lo=0.1, hi=0.9, change=-0.01, change_lo=-0.02, change_hi=0.0,
                              flip_change=0.05, flip_lo=0.04, flip_hi=0.06).to_csv(out / "resample_shares.csv", index=False)
    pd.DataFrame([{"dataset": d, "method": m, "residual": 0.4, "lo": 0.0, "hi": 0.8,
                   "change": -0.01, "change_lo": -0.02, "change_hi": 0.0}
                  for d in FAMILIES for m in METHODS]).to_csv(out / "residual.csv", index=False)
    return out


@pytest.mark.parametrize("module, name", [(fig_accuracy, "accuracy"), (fig_probes, "probes"),
                                          (fig_accuracy_change, "accuracy_change"), (fig_flips, "flips"),
                                          (fig_encoded_vs_used, "encoded_vs_used")])
def test_each_figure_is_written(results, tmp_path, module, name):
    module.main(results, tmp_path / "figures")
    assert (tmp_path / "figures" / f"{name}.pdf").exists() and (tmp_path / "figures" / f"{name}.png").exists()


@pytest.mark.parametrize("module", [tab_reproduction, tab_planted, fig_accuracy, fig_probes, fig_accuracy_change,
                                    fig_flips, fig_encoded_vs_used, fig_memorization])
def test_nothing_is_written_before_make_tables(tmp_path, module):
    module.main(tmp_path / "empty", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_accuracy_change_without_a_residual_file(results, tmp_path):
    (results / "residual.csv").unlink()
    fig_accuracy_change.main(results, tmp_path / "figures")
    assert (tmp_path / "figures" / "accuracy_change.pdf").exists()


@pytest.mark.parametrize("module, name", [(fig_accuracy_change, "accuracy_change"), (fig_flips, "flips")])
def test_part2_figures_leave_out_the_profile_reference(results, tmp_path, module, name):
    shares = pd.read_csv(results / "resample_shares.csv")
    pd.concat([shares, shares.head(1).assign(dataset="prism", method="profile")]).to_csv(
        results / "resample_shares.csv", index=False)
    module.main(results, tmp_path / "figures")
    assert (tmp_path / "figures" / f"{name}.pdf").exists()


def test_probes_figure_leaves_out_methods_outside_the_audit(results, tmp_path):
    probes = pd.read_csv(results / "probes.csv")
    pd.concat([probes, probes.head(1).assign(method="axes")]).to_csv(results / "probes.csv", index=False)
    fig_probes.main(results, tmp_path / "figures")
    assert (tmp_path / "figures" / "probes.pdf").exists()


def uf_p2_memorization_inputs(results, methods):
    """UF-P2 rows for the memorization figure: flips per method, train and test per subset."""
    pd.DataFrame([{"dataset": "uf_p2", "method": m, "family": "type", "flip_change": 0.05, "flip_lo": 0.04,
                   "flip_hi": 0.06, "flip_full_use": 0.24} for m in methods if m != "shared_bt"]).to_csv(
        results / "resample_shares.csv", index=False)
    pd.DataFrame([{"dataset": "uf_p2", "method": m, "subset": s, "acc_train": 0.7, "train_lo": 0.68,
                   "train_hi": 0.72, "acc_test": 0.6, "test_lo": 0.57, "test_hi": 0.63}
                  for m in methods for s in ("all", "disagree", "agree")]).to_csv(
        results / "train_accuracy.csv", index=False)


def test_memorization_figure_draws_the_methods_present(results, tmp_path):
    uf_p2_memorization_inputs(results, ["shared_bt", "icl", "type_oracle"])  # no axes, PLUS or VPL
    fig_memorization.main(results, tmp_path / "figures")
    assert (tmp_path / "figures" / "memorization.pdf").exists()


def test_memorization_figure_without_the_perfect_use_column(results, tmp_path):
    uf_p2_memorization_inputs(results, ["shared_bt", "icl"])
    shares = pd.read_csv(results / "resample_shares.csv")
    shares.drop(columns="flip_full_use").to_csv(results / "resample_shares.csv", index=False)
    fig_memorization.main(results, tmp_path / "figures")
    assert (tmp_path / "figures" / "memorization.pdf").exists()


def test_memorization_figure_needs_uf_p2_training_accuracy(results, tmp_path):
    fig_memorization.main(results, tmp_path / "figures")  # fixture: Pets and PRISM, no train_accuracy.csv
    pd.DataFrame([{"dataset": "pets", "method": "icl", "subset": "all", "acc_train": 1.0, "train_lo": 1.0,
                   "train_hi": 1.0, "acc_test": 1.0, "test_lo": 1.0, "test_hi": 1.0}]).to_csv(
        results / "train_accuracy.csv", index=False)
    fig_memorization.main(results, tmp_path / "figures")
    assert not (tmp_path / "figures").exists()


def test_perfect_use_line_reads_the_reference_from_the_results():
    rows = pd.DataFrame({"dataset": ["pets", "uf_p2", "uf_p2", "prism"],
                         "flip_full_use": [0.5, 0.24, 0.24, np.nan]})
    assert fig_flips.full_use(rows) == pytest.approx({"pets": 50.0, "uf_p2": 24.0})
    assert fig_flips.full_use(rows.drop(columns="flip_full_use")) == {}


def test_flips_figure_skips_results_without_flip_columns(results, tmp_path):
    shares = pd.read_csv(results / "resample_shares.csv")
    shares.drop(columns=["flip_change", "flip_lo", "flip_hi"]).to_csv(results / "resample_shares.csv", index=False)
    fig_flips.main(results, tmp_path / "figures")
    assert not (tmp_path / "figures").exists()


def test_planted_table_puts_each_check_next_to_real_prism(results, tmp_path):
    tab_planted.main(results, tmp_path)
    assert not (tmp_path / "generated").exists()  # no planted rows yet
    acc, gains = pd.read_csv(results / "accuracy.csv"), pd.DataFrame([
        {"dataset": "prism", "method": "profile", "subset": "all", "gain": -0.003, "lo": -0.018, "hi": 0.012},
        {"dataset": "prism_planted_short", "method": "profile", "subset": "all", "gain": 0.1, "lo": 0.07, "hi": 0.13},
        {"dataset": "prism_planted_short", "method": "profile", "subset": "agree", "gain": 9.0, "lo": 9.0, "hi": 9.0},
    ])
    planted = pd.DataFrame([{"dataset": "prism_planted_short", "method": m, "subset": "all", "n_seeds": 1,
                             "n_pairs": 1000, "acc": a, "lo": a - 0.03, "hi": a + 0.03}
                            for m, a in (("shared_bt", 0.586), ("profile", 0.686))])
    pd.concat([acc, planted]).to_csv(results / "accuracy.csv", index=False)
    gains.to_csv(results / "gains.csv", index=False)
    tab_planted.main(results, tmp_path)
    tex = (tmp_path / "generated" / "planted.tex").read_text()
    assert tex.startswith("% Generated by scripts/figures/tab_planted.py")
    assert r"Real PRISM & 1 & 60.0\pmci{5.0} & 62.0\pmci{2.0} & $-$0.3\pmci{1.5} \\" in tex
    assert r"One gender prefers the shorter response & 1 & 58.6\pmci{3.0} & 68.6\pmci{3.0} & 10.0\pmci{3.0} \\" in tex
    assert "reversed" not in tex  # that check has no rows here


def test_encoded_vs_used_skips_families_without_a_share(results, tmp_path):
    shares = pd.read_csv(results / "resample_shares.csv")
    shares.assign(family="other").to_csv(results / "resample_shares.csv", index=False)
    fig_encoded_vs_used.main(results, tmp_path / "figures")
    assert not (tmp_path / "figures").exists()


def test_reproduction_table_puts_ours_next_to_published(results, tmp_path):
    tab_reproduction.main(results, tmp_path)
    tex = (tmp_path / "generated" / "reproduction.tex").read_text()
    assert r"\multicolumn{2}{c}{Pets} & \multicolumn{2}{c}{PRISM}" in tex  # paper order, UF-P2 absent
    assert r"ICL & \textbf{60.0}\pmci{5.0} & 100.0 & \textbf{60.0}\pmci{5.0} & 60.1" in tex
    assert r"Profile only (ours) & -- & -- & \textbf{62.0}\pmci{2.0} & --" in tex


def test_reproduction_table_adds_uf_p2_disagree_pairs_and_drops_zero_width_cis(results, tmp_path):
    acc = pd.read_csv(results / "accuracy.csv")
    uf = [{"dataset": "uf_p2", "method": m, "subset": s, "n_seeds": 3, "n_pairs": 2000, "acc": a, "lo": lo, "hi": hi}
          for m in ("shared_bt", "icl") for s, a, lo, hi in (("all", 0.59, 0.57, 0.61), ("disagree", 0.5, 0.47, 0.53))]
    perfect = acc.assign(acc=1.0, lo=1.0, hi=1.0)[(acc.dataset == "pets") & (acc.method == "icl")]
    rest = acc[~((acc.dataset == "pets") & (acc.method == "icl"))]
    pd.concat([rest, perfect, pd.DataFrame(uf)]).to_csv(results / "accuracy.csv", index=False)
    tab_reproduction.main(results, tmp_path)
    tex = (tmp_path / "generated" / "reproduction.tex").read_text()
    assert r"\multicolumn{3}{c}{UF-P2}" in tex and r"\cmidrule(lr){4-6}" in tex
    assert r"ICL & \textbf{100.0} & 100.0 & \textbf{59.0}\pmci{2.0} & 59.6 & \textbf{50.0} &" in tex
    assert r"VPL & \textbf{60.0}\pmci{5.0} & 100.0 & -- & 58.4 & -- &" in tex

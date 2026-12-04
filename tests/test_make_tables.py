"""make_tables on fixture runs with known answers."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from zaudit.stats import accuracy_bootstrap, pair_accuracy, paired_user_bootstrap

spec = importlib.util.spec_from_file_location(
    "make_tables", Path(__file__).resolve().parents[1] / "scripts/make_tables.py"
)
make_tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_tables)
AUDIT = {"n_boot": 200, "min_gain_for_share": 0.005}


def write_run(root, stage, dataset, method, seed=0, status="finished", dirty=False):
    path = root / stage / dataset / method / f"seed{seed}"
    path.mkdir(parents=True)
    (path / "meta.json").write_text(json.dumps(
        {"dataset": dataset, "method": method, "seed": seed, "status": status, "git": {"dirty": dirty}}))
    return path


def preds(n_correct, n=10):
    return pd.DataFrame({"user_id": [f"u{i}" for i in range(n)], "pair_id": [f"p{i}" for i in range(n)],
                         "p":[0.9] * n_correct + [0.1] * (n - n_correct), "label": 1,
                         "disagree": [i % 2 == 0 for i in range(n)],
                         "target_in_history": [i == 0 for i in range(n)]})


def test_tables_from_fixture_runs(tmp_path):
    out, results = tmp_path / "outputs", tmp_path / "results"
    for method, correct in (("shared_bt", 5), ("icl", 10)):
        preds(correct).to_parquet(write_run(out, "train", "pets", method) / "predictions_test.parquet")
    preds(6).to_parquet(write_run(out, "erase", "pets", "icl") / "predictions_erased_type.parquet")
    for seed, sel in ((0, 0.4), (1, 0.5)):
        pd.DataFrame([{"family": "type", "score": 0.5 + sel, "control": 0.5, "selectivity": sel}]).to_csv(
            write_run(out, "probe", "pets", "icl", seed) / "probes.csv", index=False)

    make_tables.main(out, results, tmp_path / "processed", AUDIT)

    acc = pd.read_csv(results / "accuracy.csv").set_index(["method", "subset"]).acc
    assert acc["icl", "all"] == 1.0 and acc["shared_bt", "all"] == 0.5
    assert acc["shared_bt", "disagree"] == pytest.approx(3 / 5)
    assert acc["shared_bt", "agree"] == pytest.approx(2 / 5)
    assert acc["shared_bt", "target_not_in_history"] == pytest.approx(4 / 9)
    gains = pd.read_csv(results / "gains.csv").set_index("subset")
    assert set(gains.method) == {"icl"}  # shared BT has no gain over itself
    assert gains.loc["all", "gain"] == pytest.approx(0.5)
    assert gains.loc["disagree", "gain"] == pytest.approx(0.4) and gains.loc["agree", "gain"] == pytest.approx(0.6)
    assert gains.loc["agree", "lo"] < 0.6 < gains.loc["agree", "hi"]
    gs = pd.read_csv(results / "gain_shares.csv").iloc[0]
    assert gs.gain_share == pytest.approx(0.8) and gs.residual == pytest.approx(0.2) and gs.passes_check
    probe = pd.read_csv(results / "probes.csv").iloc[0]
    assert probe.n_seeds == 2 and probe.selectivity == pytest.approx(0.45) and probe.lo < 0.45 < probe.hi
    assert not (results / "raw_history_reference.csv").exists()


def test_erased_probes_are_aggregated_per_probe(tmp_path):
    for seed, (lin, mlp) in ((0, (0.0, 0.3)), (1, (0.02, 0.5))):
        pd.DataFrame([{"family": "type", "probe": p, "score": 0.5 + sel, "control": 0.5, "selectivity": sel}
                      for p, sel in (("linear", lin), ("mlp", mlp))]).to_csv(
            write_run(tmp_path, "erase", "pets", "icl", seed) / "probes_erased.csv", index=False)
    write_run(tmp_path, "erase", "pets", "vpl")  # an erase run from before probes_erased existed
    table = make_tables.probe_table(tmp_path, "erase", "probes_erased.csv").set_index("probe")
    assert list(table.method) == ["icl", "icl"] and (table.n_seeds == 2).all()
    assert table.loc["linear", "selectivity"] == pytest.approx(0.01)
    assert table.loc["mlp", "selectivity"] == pytest.approx(0.4)


def test_accuracy_is_the_mean_over_seeds(tmp_path):
    for seed, correct in ((0, 4), (1, 8)):
        preds(correct).to_parquet(
            write_run(tmp_path, "train", "pets", "icl", seed) / "predictions_test.parquet")
    row = make_tables.accuracy_table(tmp_path, AUDIT).iloc[0]
    assert row.n_seeds == 2 and row.n_pairs == 10 and row.acc == pytest.approx(0.6)


@pytest.mark.parametrize("bad", [{"status": "running"}, {"dirty": True}])
def test_unfinished_and_dirty_runs_are_ignored(tmp_path, bad):
    preds(9).to_parquet(write_run(tmp_path, "train", "pets", "icl", **bad) / "predictions_test.parquet")
    assert make_tables.accuracy_table(tmp_path, AUDIT).empty


def test_tuning_runs_are_never_aggregated(tmp_path):
    preds(9).to_parquet(write_run(tmp_path, "tune_e2_lr9e-06", "pets", "icl") / "predictions_test.parquet")
    assert make_tables.accuracy_table(tmp_path, AUDIT).empty


def test_gain_share_needs_the_same_seed_shared_model(tmp_path):
    preds(5).to_parquet(write_run(tmp_path, "train", "pets", "shared_bt", 1) / "predictions_test.parquet")
    preds(9).to_parquet(write_run(tmp_path, "train", "pets", "icl", 0) / "predictions_test.parquet")
    preds(6).to_parquet(write_run(tmp_path, "erase", "pets", "icl", 0) / "predictions_erased_type.parquet")
    assert make_tables.gain_share_table(tmp_path, AUDIT).empty


def test_undefined_gain_share_neither_passes_nor_fails(tmp_path):
    for method in ("shared_bt", "vpl"):
        preds(7).to_parquet(write_run(tmp_path, "train", "pets", method) / "predictions_test.parquet")
    preds(6).to_parquet(write_run(tmp_path, "erase", "pets", "vpl") / "predictions_erased_type.parquet")
    row = make_tables.gain_share_table(tmp_path, AUDIT).iloc[0]
    assert np.isnan(row.gain_share) and row.passes_check is None


def test_resample_shares_from_fixture_runs(tmp_path):
    for method, correct in (("shared_bt", 5), ("icl", 10)):
        preds(correct).to_parquet(write_run(tmp_path, "train", "pets", method) / "predictions_test.parquet")
    # two donors per user: own class (always right) and other class (right for 2 of 10 users)
    users = [f"u{i}" for i in range(10)]
    donor_rows = pd.DataFrame({
        "user_id": users * 2, "pair_id": [u.replace("u", "p") for u in users * 2],
        "p": [0.9] * 10 + [0.9] * 2 + [0.1] * 8, "label": 1,
        "w_resampled": 0.5, "w_control": [1.0] * 10 + [0.0] * 10})
    donor_rows.to_parquet(write_run(tmp_path, "resample", "pets", "icl") / "predictions_resampled_type.parquet")
    row = make_tables.resample_table(tmp_path, AUDIT).iloc[0]
    assert row.acc_control == 1.0 and row.acc_resampled == pytest.approx(0.6)
    assert row.gain_share == pytest.approx(0.8) and row.passes_check
    assert row.change == pytest.approx(-0.4) and row.change_lo < -0.4 < row.change_hi
    # icl prefers chosen everywhere; the other-class donors flip 8 of 10 pairs, at half weight
    assert row.flip_control == 0.0 and row.flip_resampled == pytest.approx(0.4)
    assert row.flip_change == pytest.approx(0.4)


def test_flips_show_a_swap_that_moves_predictions_without_changing_accuracy(tmp_path):
    # read but useless: the swap reverses every preference, so right and wrong trade places
    for method, correct in (("shared_bt", 5), ("icl", 5)):
        preds(correct).to_parquet(write_run(tmp_path, "train", "prism", method) / "predictions_test.parquet")
    own = preds(5)
    pd.concat([own.assign(w_resampled=0.0, w_control=1.0),
               own.assign(p=1 - own.p, w_resampled=1.0, w_control=0.0)]).to_parquet(
        write_run(tmp_path, "resample", "prism", "icl") / "predictions_resampled_topic.parquet")
    row = make_tables.resample_table(tmp_path, AUDIT).iloc[0]
    assert row.change == pytest.approx(0.0)
    assert row.flip_control == 0.0 and row.flip_change == pytest.approx(1.0)


def test_change_is_defined_when_the_gain_is_negative(tmp_path):
    # shared BT beats the personalized model: no share, but the swap's cost is still measured
    for method, correct in (("shared_bt", 10), ("icl", 8)):
        preds(correct).to_parquet(write_run(tmp_path, "train", "prism", method) / "predictions_test.parquet")
    users = [f"u{i}" for i in range(10)]
    pd.DataFrame({"user_id": users * 2, "pair_id": [u.replace("u", "p") for u in users * 2], "p":[0.9] * 8 + [0.1] * 2 + [0.9] * 4 + [0.1] * 6, "label": 1,
                  "w_resampled": [0.0] * 10 + [1.0] * 10, "w_control": [1.0] * 10 + [0.0] * 10}).to_parquet(
        write_run(tmp_path, "resample", "prism", "icl") / "predictions_resampled_gender.parquet")
    row = make_tables.resample_table(tmp_path, AUDIT).iloc[0]
    assert np.isnan(row.gain_share) and row.frac_undefined == 1.0
    assert row.change == pytest.approx(-0.4) and np.isfinite(row.change_lo) and np.isfinite(row.change_hi)


def test_raw_history_reference_counts_unclear_as_wrong(tmp_path):
    path = write_run(tmp_path / "outputs", "summarize", "uf_p2", "plus_untrained")
    answers = ["Helpfulness.", "honesty", "both helpfulness and honesty", "honesty"]
    (path / "generations.jsonl").write_text(
        "\n".join(json.dumps({"id": f"h{i}", "task": "type", "text": t}) for i, t in enumerate(answers)))
    (tmp_path / "processed/uf_p2").mkdir(parents=True)
    pd.DataFrame({"user_id": list("abcd"), "history_id": [f"h{i}" for i in range(4)], "split": "test",
                  "user_type": ["helpfulness", "honesty"] * 2, "type_known": [True, True, False, True]}
                 ).to_parquet(tmp_path / "processed/uf_p2/examples.parquet")
    table = make_tables.reference_table(tmp_path / "outputs", tmp_path / "processed", AUDIT).set_index("subset")
    assert table.loc["all", "score"] == pytest.approx(0.75)
    assert table.loc["all", "frac_unclear"] == 0.25
    assert table.loc["type_known", "score"] == 1.0


def test_fast_bootstrap_agrees_with_the_slow_one():
    rng = np.random.default_rng(0)
    users = np.repeat([f"u{i}" for i in range(80)], 5)
    dfs = {k: pd.DataFrame({"user_id": users, "p": rng.random(400) + shift, "label": 1})
           for k, shift in (("a", 0.2), ("b", 0.0))}
    fast = accuracy_bootstrap(dfs, lambda a: a["a"] - a["b"], n_boot=1500)
    slow = paired_user_bootstrap(dfs, lambda d: pair_accuracy(d["a"]) - pair_accuracy(d["b"]), n_boot=1500)
    for key in ("estimate", "lo", "hi"):
        assert fast[key] == pytest.approx(slow[key], abs=0.015)


def test_fast_bootstrap_reports_undefined():
    ci = accuracy_bootstrap({"a": preds(5)}, lambda a: float("nan"), n_boot=20)
    assert ci["frac_undefined"] == 1.0 and np.isnan(ci["lo"])


def test_residual_from_fixture_runs(tmp_path):
    for method, correct in (("shared_bt", 5), ("icl", 10)):
        preds(correct).to_parquet(write_run(tmp_path, "train", "pets", method) / "predictions_test.parquet")
    # one lookalike per user, right for 8 of 10 users: 2 of the 5 gained points are lost
    lookalike = preds(8).assign(weight=1.0)
    lookalike.to_parquet(write_run(tmp_path, "resample", "pets", "icl") / "predictions_lookalike.parquet")
    row = make_tables.residual_table(tmp_path, AUDIT).iloc[0]
    assert row.acc_lookalike == pytest.approx(0.8)
    assert row.residual == pytest.approx(0.4) and row.n_users == 10
    assert row.change == pytest.approx(-0.2)


def test_resample_runs_without_a_lookalike_file_are_skipped(tmp_path):
    for method in ("shared_bt", "icl"):
        preds(5).to_parquet(write_run(tmp_path, "train", "pets", method) / "predictions_test.parquet")
    write_run(tmp_path, "resample", "pets", "icl")  # from before the residual arm existed
    assert make_tables.residual_table(tmp_path, AUDIT).empty


def test_train_accuracy_pairs_training_with_test_predictions(tmp_path):
    out = tmp_path / "outputs"
    icl = write_run(out, "train", "uf_p2", "icl")
    preds(10).to_parquet(icl / "predictions_train.parquet")
    preds(5).to_parquet(icl / "predictions_test.parquet")
    # trained before train.py scored train: the training predictions come from score_train
    preds(4).to_parquet(write_run(out, "train", "uf_p2", "plus_untrained") / "predictions_test.parquet")
    preds(8).to_parquet(write_run(out, "score_train", "uf_p2", "plus_untrained") / "predictions_train.parquet")
    # no training predictions anywhere (a dirty score_train run does not count)
    preds(5).to_parquet(write_run(out, "train", "uf_p2", "shared_bt") / "predictions_test.parquet")
    preds(9).to_parquet(write_run(out, "score_train", "uf_p2", "shared_bt", dirty=True) / "predictions_train.parquet")

    t = make_tables.train_accuracy_table(out, AUDIT).set_index(["method", "subset"])
    assert set(t.index.get_level_values("method")) == {"icl", "plus_untrained"}
    assert t.loc[("icl", "all"), "acc_train"] == 1.0 and t.loc[("icl", "all"), "acc_test"] == 0.5
    assert t.loc[("icl", "all"), "gap"] == pytest.approx(0.5)
    assert t.loc[("plus_untrained", "all"), "gap"] == pytest.approx(0.8 - 0.4)
    assert t.loc[("icl", "disagree"), "acc_test"] == pytest.approx(3 / 5)
    assert t.loc[("icl", "all"), "test_lo"] < 0.5 < t.loc[("icl", "all"), "test_hi"]


def test_train_accuracy_is_empty_without_training_predictions(tmp_path):
    out = tmp_path / "outputs"
    preds(5).to_parquet(write_run(out, "train", "uf_p2", "icl") / "predictions_test.parquet")
    assert make_tables.train_accuracy_table(out, AUDIT).empty


def test_full_use_flips_count_only_what_a_history_reader_could_flip():
    resampled = pd.DataFrame({
        "user_type": ["a"] * 4, "donor_class": ["b", "b", "b", "a"],
        "disagree": [True, False, True, True],      # 2nd: the types agree on the pair
        "type_known": [True, True, False, True],    # 3rd: both types share this history
        "weight": 0.25})                            # 4th: donor of the user's own type
    assert make_tables.full_use_flips(resampled) == pytest.approx(0.25)
    assert np.isnan(make_tables.full_use_flips(resampled.drop(columns="type_known")))

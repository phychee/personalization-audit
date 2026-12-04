"""Tests for the helpers the stage scripts share."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from zaudit import pipeline
from zaudit.config import compose
from zaudit.data import vpl_text
from zaudit.stats import pair_accuracy


def frame(n=8):
    return pd.DataFrame({
        "pair_id": [f"train_{i}" for i in range(n)],
        "user_id": [f"u{i}" for i in range(n)],
        "history_id": [f"h{i}" for i in range(n)],
        "question_set": [f"q{i // 2}" for i in range(n)],
        "user_type": ["cat", "dog"] * (n // 2),
        "type_known": True, "disagree": True, "target_in_history": False,
        "prompt": "P", "history": "H", "chosen": "C", "rejected": "R",
        "past": [[{"prompt": "p", "chosen": "c", "rejected": "r"}]] * n,
        "split": ["train"] * (n - 2) + ["test"] * 2,
        "fit": [True] * (n - 2) + [False] * 2,
        "val": [True] + [False] * (n - 1),
        "tune": [False] + [True] * (n - 3) + [False] * 2,
    })


def test_final_runs_need_recorded_epochs():
    cfg = compose("pets", "icl", 0)
    cfg["dataset"]["tuned"]["icl"]["epochs"] = None
    with pytest.raises(ValueError, match="epochs not chosen"):
        pipeline.train_params(cfg)


def test_final_runs_use_the_tuned_values():
    cfg = compose("uf_p2", "vpl", 0)
    cfg["dataset"]["tuned"]["vpl"] = {"epochs": 3, "lr": 3e-4}
    params = pipeline.train_params(cfg)
    assert (params["epochs"], params["lr"], params["batch_size"]) == (3, 3e-4, 256)


def test_tuning_runs_take_the_command_line_over_recorded_values():
    cfg = compose("pets", "vpl", 0, ["tune=true", "train.epochs=7"])
    cfg["dataset"]["tuned"]["vpl"] = {"epochs": 3, "lr": 3e-4}
    params = pipeline.train_params(cfg)
    assert params["epochs"] == 7 and params["lr"] == pytest.approx(9e-6)


def test_configured_numbers_are_numbers():
    # YAML reads `1e-4` (no dot) as a string
    for dataset in ("pets", "uf_p2"):
        cfg = compose(dataset, "vpl", 0)
        assert isinstance(cfg["train"]["lr"], float)
        assert isinstance(cfg["dataset"]["vpl_kl_loss_weight"], float)


def test_tuning_never_sees_test():
    df = frame()
    train, held = pipeline.fit_and_eval_rows(df, tune=True)
    assert set(train.split) == set(held.split) == {"train"} and not set(train.pair_id) & set(held.pair_id)
    assert set(pipeline.fit_and_eval_rows(df, tune=False)[1].split) == {"test"}


def test_predictions_count_ties_as_errors_and_survive_large_margins():
    preds = pipeline.predictions(frame(4), [1.0, 0.0, 0.5, 1000.0], [0.0, 1.0, 0.5, -1000.0])
    assert preds.p[0] == pytest.approx(1 / (1 + np.exp(-1))) and preds.p[3] == 1.0
    assert pair_accuracy(preds) == 0.5


def test_train_rm_rows_carry_the_summary_only_for_plus():
    df, summaries = frame().head(2), {"h0": "S0", "h1": "S1"}
    plus = pipeline.train_rm_rows(df, "plus_untrained", summaries)
    assert "S1" in plus[1]["chosen"][0]["content"] and plus[1]["rejected"][1]["content"] == "R"
    assert pipeline.train_rm_rows(df, "shared_bt", {})[0]["chosen"][0]["content"] == "P"


def test_vpl_rows():
    emb = {vpl_text("p", "c"): [1.0], vpl_text("p", "r"): [2.0]}
    rows = list(pipeline.vpl_rows(frame().head(2), emb))
    assert [sub for sub, _ in rows] == ["harmless", "helpful"]
    assert rows[0][1]["contexts"] == [{"embedding_chosen": [1.0], "embedding_rejected": [2.0]}]


def test_probe_users_are_train_then_test_and_disjoint():
    users = pipeline.probe_users(frame())
    assert users.split.tolist() == ["probe_train"] * 6 + ["probe_test"] * 2
    assert users.user_id.is_unique


def test_sample_fit_users_keeps_mirrored_users_together():
    users = pipeline.sample_fit_users(frame(), n_max=5, seed=0)
    assert len(users) == 4 and (users.question_set.value_counts() == 2).all() and users.fit.all()


def test_vpl_export_is_reordered_and_checked(tmp_path):
    np.savez(tmp_path / "test.npz", pair_id=np.array(["a", "b"]), z=np.array([[1.0], [2.0]]))
    assert pipeline.load_vpl_export(tmp_path, "test", ["b", "a"])["z"].ravel().tolist() == [2.0, 1.0]
    with pytest.raises(ValueError, match="lacks 1"):
        pipeline.load_vpl_export(tmp_path, "test", ["a", "missing"])


def test_vpl_decoder_matches_the_module():
    nn = torch.nn
    mlp = nn.Sequential(nn.Linear(5, 4), nn.LeakyReLU(0.2), nn.Linear(4, 4), nn.LeakyReLU(0.2), nn.Linear(4, 1))
    rewards = pipeline.vpl_decoder({f"_model.{k}": v for k, v in mlp.state_dict().items()})
    e, z = np.ones((3, 2), np.float32), np.arange(9, dtype=np.float32).reshape(3, 3)
    expected = mlp(torch.from_numpy(np.concatenate([e, z], 1)))[:, 0].detach().numpy()
    np.testing.assert_allclose(rewards(e, z), expected)


def test_finished_refuses_missing_and_unfinished_runs(tmp_path):
    with pytest.raises(FileNotFoundError):
        pipeline.finished(tmp_path)
    (tmp_path / "meta.json").write_text(json.dumps({"status": "running"}))
    with pytest.raises(FileNotFoundError):
        pipeline.finished(tmp_path)
    (tmp_path / "meta.json").write_text(json.dumps({"status": "finished"}))
    assert pipeline.finished(tmp_path) == tmp_path


def test_empty_summary_gets_a_placeholder(monkeypatch):
    monkeypatch.setattr(pipeline, "load_generations", lambda *a: {"h": "##Summary"})
    assert pipeline.load_summaries("pets", "plus_untrained") == {"h": "None."}
    assert pipeline.load_summaries("pets", "icl") == {}


def test_type_oracle_rows_state_each_users_own_type():
    df = pd.DataFrame({"prompt": ["P", "P"], "history": ["HISTORY"] * 2, "history_id": ["h"] * 2,
                       "user_type": ["honesty", "helpfulness"], "chosen": ["C"] * 2, "rejected": ["R"] * 2})
    rows = pipeline.train_rm_rows(df, "type_oracle", {})
    first, second = (r["chosen"][0]["content"] for r in rows)
    assert "honesty." in first and "helpfulness." in second and "HISTORY" not in first


def test_type_oracle_refuses_rows_without_a_type():
    df = pd.DataFrame({"prompt": ["P"], "history": ["H"], "history_id": ["h"], "user_type": [None]})
    with pytest.raises(ValueError, match="not PRISM"):
        pipeline.render(df, "type_oracle", {})


def test_type_oracle_final_runs_read_its_tuned_epochs():
    cfg = compose("uf_p2", "type_oracle", 0)
    assert cfg["method"] == {"name": "type_oracle", "has_z": False}
    assert pipeline.train_params(cfg)["epochs"] == 4

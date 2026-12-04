"""The stages on PRISM's shapes: persons in test and fit, missing labels, rating vectors."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from zaudit import pipeline
from zaudit.config import compose
from zaudit.data import STATED_PREFS
from zaudit.probes import probe_score
from zaudit.resample import arms, donors

ROOT = Path(__file__).resolve().parents[1]
SP = ["sp_a", "sp_b"]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def persons(n=8):
    """Each person has a train row and a test row; the first half fits."""
    rows = []
    for i in range(n):
        for split in ("train", "test"):
            rows.append({"user_id": f"p{i}", "split": split, "fit": split == "train" and i < n // 2,
                         "gender": [None, "F", "M", "F"][i % 4], "sp_a": float(i), "sp_b": float(-i)})
    return pd.DataFrame(rows)


def test_probe_test_leaves_out_persons_who_fit():
    users = pipeline.probe_users(persons())
    train, test = (set(users[users.split == s].user_id) for s in ("probe_train", "probe_test"))
    assert train == {"p0", "p1", "p2", "p3"} and test == {"p4", "p5", "p6", "p7"}


def test_family_labels_single_and_several_columns():
    users = persons().drop_duplicates("user_id")
    y, known = pipeline.family_labels(users, {"column": "gender"})
    assert y.shape == (8,) and known.tolist() == [False, True, True, True] * 2
    y, known = pipeline.family_labels(users, {"column": SP})
    assert y.shape == (8, 2) and y.dtype == float and known.all()


def test_prism_rows_go_to_one_vpl_subset():
    df = pd.DataFrame({"pair_id": ["a"], "user_type": [None], "prompt": "p", "chosen": "c",
                       "rejected": "r", "past": [[{"prompt": "q", "chosen": "x", "rejected": "y"}]]})
    emb = {t: [0.0] for t in ("Human: q\n\nAssistant: x", "Human: q\n\nAssistant: y")}
    assert [sub for sub, _ in pipeline.vpl_rows(df, emb)] == ["8"]


def test_extract_z_keeps_every_family_column():
    columns = load_script("extract_z").user_columns(compose("prism", "icl", 0))
    assert {"gender", "age_group", "region", "topic", "sp_values", "sp_helpfulness"} <= set(columns)
    assert len(columns) == len(set(columns))


def test_prism_config_is_complete():
    cfg = compose("prism", "vpl", 0)["dataset"]
    assert isinstance(cfg["vpl_kl_loss_weight"], float)
    for family, spec in cfg["families"].items():
        assert set(spec) == {"kind", "column", "match"}, family
        assert family not in spec["match"]


def test_profile_rows_carry_each_persons_survey_answers():
    df = persons(2).assign(prompt="P", history="HISTORY", history_id="h", chosen="C", rejected="R",
                           age_group="25-34", region="Europe", **{f"sp_{n}": 50.0 for n in STATED_PREFS})
    rows = pipeline.train_rm_rows(df, "profile", {})
    assert "gender: not given" in rows[0]["chosen"][0]["content"]
    assert "gender: F" in rows[2]["chosen"][0]["content"] and "HISTORY" not in rows[2]["chosen"][0]["content"]


def test_profile_refuses_data_without_a_survey():
    df = persons(2).drop(columns="gender").assign(prompt="P", history="H", history_id="h")
    with pytest.raises(ValueError, match="PRISM only"):
        pipeline.render(df, "profile", {})


def test_profile_final_runs_read_its_tuned_epochs():
    cfg = compose("prism", "profile", 0)
    assert cfg["method"] == {"name": "profile", "has_z": False}
    assert pipeline.train_params(cfg)["epochs"] == cfg["dataset"]["tuned"]["profile"]["epochs"] == 1
    cfg["dataset"]["tuned"]["profile"]["epochs"] = None
    with pytest.raises(ValueError, match="epochs not chosen"):
        pipeline.train_params(cfg)


@pytest.mark.parametrize("dataset, mode", [("prism_planted", None), ("prism_planted_short", "shorter")])
def test_planted_prism_trains_only_the_methods_that_skip_the_history(dataset, mode):
    cfg = compose(dataset, "profile", 0)
    assert cfg["dataset"]["planted"].get("mode") == mode
    assert cfg["dataset"]["planted"]["column"] == "gender"
    assert pipeline.train_params(cfg)["epochs"] == 1
    for method in ("icl", "plus_untrained", "vpl"):  # their history labels are not relabelled
        with pytest.raises(KeyError):
            pipeline.train_params(compose(dataset, method, 0))


def test_only_prism_icl_final_runs_use_batch_size_128():
    def final_batch(dataset, method):
        cfg = compose(dataset, method, 0)
        cfg["dataset"]["tuned"][method]["epochs"] = 1
        return pipeline.train_params(cfg)["batch_size"]

    assert final_batch("prism", "icl") == 128  # PLUS Table 14
    assert final_batch("prism", "shared_bt") == 256
    assert final_batch("uf_p2", "icl") == 256


def test_ordinal_probe_scores_the_mean_spearman_of_several_ratings():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 4))
    y = np.stack([x[:, 0], rng.normal(size=400)], axis=1)  # one rating readable, one noise
    res = probe_score(x[:200], y[:200], x[200:], y[200:], kind="ordinal", n_control=2)
    assert 0.35 < res["score"] < 0.6  # about (1 + 0) / 2


def donor_users(n=24):
    rng = np.random.default_rng(1)
    return pd.DataFrame({"user_id": [f"u{i:02d}" for i in range(n)],
                         "gender": ["F", "M"] * (n // 2),
                         "region": ["EU"] * (n // 2) + ["US"] * (n // 2),
                         "sp_a": rng.normal(size=n), "sp_b": rng.normal(size=n)})


def test_users_missing_a_label_or_match_get_no_donors():
    u = donor_users()
    u.loc[0, "gender"] = None
    u.loc[1, "region"] = None
    table = donors(u, "gender", ["region"], 3, 0)
    assert not ({"u00", "u01"} & set(table.user_id) | {"u00", "u01"} & set(table.donor_id))


def test_cells_with_one_class_get_no_donors():
    u = donor_users()
    u.loc[u.region == "US", "gender"] = "F"
    table = donors(u, "gender", ["region"], 3, 0)
    assert set(table.user_id) == set(u[u.region == "EU"].user_id)


def test_rating_donors_match_the_cell_and_control_takes_the_nearest():
    u = donor_users()
    table = donors(u, SP, ["region"], 3, 0, kind="ordinal")
    region = u.set_index("user_id").region
    assert (table.user_id.map(region) == table.donor_id.map(region)).all()
    sums = table.groupby("user_id")[["w_resampled", "w_control"]].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0)
    # the nearest user in rating space is the user itself
    control = table[table.w_control > 0]
    assert set(control[control.user_id == control.donor_id].user_id) == set(u.user_id)
    x = u.set_index("user_id")[SP]
    eu = u[u.region == "EU"].user_id
    first = eu.iloc[0]
    dist = ((x.loc[eu] - x.loc[first]) / u[SP].std(ddof=0)).pow(2).sum(axis=1).sort_values(kind="stable")
    assert set(control[control.user_id == first].donor_id) == set(dist.index[:3])


def test_arms_keep_only_their_own_rows():
    table = donors(donor_users(), SP, [], 3, 0, kind="ordinal").assign(p=0.9, label=1)
    a = arms(table)
    assert (a["resampled"].w_resampled > 0).all() and (a["control"].w_control > 0).all()
    assert len(a["resampled"]) + len(a["control"]) == len(table)


@pytest.mark.parametrize("kind, column", [("categorical", "gender"), ("ordinal", SP)])
def test_prism_families_resample_deterministically(kind, column):
    a, b = (donors(donor_users(), column, ["region"], 3, 7, kind=kind) for _ in range(2))
    pd.testing.assert_frame_equal(a, b)

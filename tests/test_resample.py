"""Resample ablation: donor tables and GS_X on cases with known answers."""
import numpy as np
import pandas as pd
import pytest

from zaudit import pipeline
from zaudit.data import PROFILE_COLUMNS, profile_text
from zaudit.resample import (
    arms,
    donors,
    lookalikes,
    resample_share,
    weighted_accuracy,
    with_donor_inputs,
)
from zaudit.stats import accuracy_bootstrap


def users(n=40):
    return pd.DataFrame({"user_id": [f"u{i:02d}" for i in range(n)],
                         "user_type": ["cat", "dog", "dog", "dog"] * (n // 4),
                         "question_set": [f"q{i % 2}" for i in range(n)]})


def test_each_users_weights_sum_to_one_in_each_arm():
    table = donors(users(), "user_type", [], n_donors=5, seed=0)
    sums = table.groupby("user_id")[["w_resampled", "w_control"]].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0)


def test_resampled_arm_weights_classes_by_their_share_of_the_cell():
    table = donors(users(), "user_type", [], n_donors=5, seed=0)
    share = table.groupby(["user_id", "donor_class"]).w_resampled.sum().unstack()
    np.testing.assert_allclose(share["cat"], 0.25)
    np.testing.assert_allclose(share["dog"], 0.75)


def test_control_donors_share_the_users_class():
    u = users()
    table = donors(u, "user_type", [], n_donors=5, seed=0).merge(u, on="user_id")
    control = table[table.w_control > 0]
    assert (control.donor_class == control.user_type).all()
    assert (table[table.donor_class != table.user_type].w_control == 0).all()


def test_donors_share_the_match_columns():
    u = users()
    q = u.set_index("user_id").question_set
    table = donors(u, "user_type", ["question_set"], n_donors=3, seed=1)
    assert (table.user_id.map(q) == table.donor_id.map(q)).all()


def test_small_cells_give_every_member_once():
    # UF-P2: a question set with one user per type
    u = pd.DataFrame({"user_id": ["a", "b"], "user_type": ["help", "honest"], "question_set": ["q", "q"]})
    table = donors(u, "user_type", ["question_set"], n_donors=5, seed=0)
    a = table[table.user_id == "a"].set_index("donor_id")
    assert sorted(a.index) == ["a", "b"]
    assert a.loc["a", "w_control"] == 1.0 and a.loc["b", "w_control"] == 0.0
    assert a.loc["a", "w_resampled"] == a.loc["b", "w_resampled"] == 0.5


def test_donors_are_deterministic_given_the_seed():
    a, b = (donors(users(), "user_type", [], 5, seed=7) for _ in range(2))
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(donors(users(), "user_type", [], 5, seed=8))


def preds_for(table, correct_if):
    """A model that is right exactly when `correct_if(row)` holds."""
    ok = table.apply(correct_if, axis=1)
    return table.assign(p=np.where(ok, 0.9, 0.1), label=1)


def test_share_is_one_when_the_model_reads_only_the_class():
    u = users()
    cls = u.set_index("user_id").user_type
    table = donors(u, "user_type", [], n_donors=5, seed=0)
    # right iff the donor's class is the user's: resampled acc = P(same class), control acc = 1
    preds = preds_for(table, lambda r: r.donor_class == cls[r.user_id])
    a = arms(preds)
    accs = {"personalized": 1.0, "shared": 0.625, "control": weighted_accuracy(a["control"]),
            "resampled": weighted_accuracy(a["resampled"])}
    assert accs["control"] == 1.0 and accs["resampled"] == pytest.approx(0.25 * 0.25 + 0.75 * 0.75)
    assert resample_share(accs) == pytest.approx(1.0)


def test_share_is_zero_when_any_donor_works():
    table = donors(users(), "user_type", [], n_donors=5, seed=0)
    a = arms(preds_for(table, lambda r: True))
    accs = {"personalized": 1.0, "shared": 0.5, **{k: weighted_accuracy(d) for k, d in a.items()}}
    assert resample_share(accs) == pytest.approx(0.0)


def test_share_is_undefined_without_a_gain():
    assert np.isnan(resample_share({"personalized": 0.6, "shared": 0.6, "control": 0.6, "resampled": 0.5}))


def test_weighted_bootstrap_matches_weighted_accuracy():
    table = donors(users(), "user_type", [], n_donors=5, seed=0)
    rng = np.random.default_rng(0)
    preds = table.assign(p=rng.random(len(table)), label=1)
    a = arms(preds)
    ci = accuracy_bootstrap(a, lambda acc: acc["resampled"] - acc["control"], n_boot=200)
    expected = weighted_accuracy(a["resampled"]) - weighted_accuracy(a["control"])
    assert ci["estimate"] == pytest.approx(expected)
    assert ci["lo"] <= ci["estimate"] <= ci["hi"]


# Lookalikes: the residual arm

def rated_users():
    return pd.DataFrame({"user_id": ["a", "b", "c", "d", "e", "f"],
                         "gender": ["F", "F", "F", "F", "M", None],
                         "sp_x": [1.0, 1.1, 5.0, 9.0, 1.0, 1.0]})


FAMILIES = {"gender": {"kind": "categorical", "column": "gender"},
            "stated": {"kind": "ordinal", "column": ["sp_x"]}}


def test_lookalikes_match_every_category_and_never_the_user():
    u = users()
    table = lookalikes(u, {"type": {"kind": "categorical", "column": "user_type"}}, n_donors=5, seed=0)
    kind = u.set_index("user_id").user_type
    assert (table.user_id != table.donor_id).all()
    assert (table.user_id.map(kind) == table.donor_id.map(kind)).all()
    np.testing.assert_allclose(table.groupby("user_id").weight.sum(), 1.0)


def test_lookalikes_take_the_nearest_ratings_within_the_cell():
    table = lookalikes(rated_users(), FAMILIES, n_donors=2, seed=0)
    assert set(table[table.user_id == "a"].donor_id) == {"b", "c"}  # d (9.0) is farther
    assert set(table[table.user_id == "d"].donor_id) == {"c", "b"}


def test_users_alone_in_their_cell_or_missing_a_family_get_no_lookalike():
    table = lookalikes(rated_users(), FAMILIES, n_donors=2, seed=0)
    assert not {"e", "f"} & set(table.user_id)  # e: only M; f: no gender
    assert not {"e", "f"} & set(table.donor_id)


def test_lookalikes_are_deterministic_given_the_seed():
    spec = {"type": {"kind": "categorical", "column": "user_type"}}
    pd.testing.assert_frame_equal(lookalikes(users(), spec, 3, seed=4), lookalikes(users(), spec, 3, seed=4))


def survey_users():
    rows = [{"user_id": u, "history": f"H{u}", "history_id": f"h{u}", "gender": g, "age_group": "18-24",
             "region": r, **{c: v for c in PROFILE_COLUMNS[3:]}}
            for u, g, r, v in (("a", "Female", "Europe", 10.0), ("b", "Male", "Americas", 90.0))]
    return pd.DataFrame(rows).set_index("user_id")


def test_profile_swap_carries_the_donors_survey_answers():
    people = survey_users()
    rows = people.loc[["a"]].reset_index().assign(donor_id="b", prompt="Q")  # user a, donor b
    swapped = with_donor_inputs(rows, people, "profile").iloc[0]
    assert swapped.history == "Hb" and swapped.gender == "Male" and swapped.region == "Americas"
    assert profile_text(swapped) == profile_text(people.loc["b"])


def test_other_methods_swap_only_the_history():
    people = survey_users()
    rows = people.loc[["a"]].reset_index().assign(donor_id="b")
    swapped = with_donor_inputs(rows, people, "icl").iloc[0]
    assert swapped.history == "Hb" and swapped.history_id == "hb" and swapped.gender == "Female"


def test_type_oracle_swap_states_the_donors_type_and_keeps_the_users():
    people = pd.DataFrame({"user_id": ["a", "b"], "user_type": ["honesty", "helpfulness"],
                           "history": ["Ha", "Hb"], "history_id": ["ha", "hb"]}).set_index("user_id")
    rows = people.loc[["a"]].reset_index().assign(donor_id="b", prompt="Q")
    swapped = with_donor_inputs(rows, people, "type_oracle")
    assert swapped.iloc[0].user_type == "honesty" and swapped.iloc[0].stated_type == "helpfulness"
    (text, _), = pipeline.render(swapped, "type_oracle", {})
    assert "helpfulness." in text and "honesty" not in text

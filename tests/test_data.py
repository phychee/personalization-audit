"""Tests for parsing and splitting PLUS's released Pets and UF-P2 files."""
from types import SimpleNamespace

import pytest

from zaudit.data import (
    STATED_PREFS,
    build_examples,
    clean_summary,
    parse_history,
    profile_text,
    type_question,
    user_message,
    vpl_text,
)

PETS_TAIL = "\n\nBased on the user's past conversation, provide a short summary of it. ##Summary"
UF_TAIL = "\n\nBased on this information, provide a short summary of it. ##Summary"


def pets_row(winner="Cats", tag="a", n=5):
    loser = "Dogs" if winner == "Cats" else "Cats"
    lines = [
        f"Talk about pets. The user chose `Assistant: {winner} {tag}{i}.` "
        f"The user rejected `Assistant: {loser} {tag}{i}."
        for i in range(n)
    ]
    return {"context": "Here is a request.\n" + "\n".join(lines) + PETS_TAIL,
            "reward_prompt": "Talk about pets.",
            "chosen": f"{winner} target.", "rejected": f"{loser} target.",
            "eval_chosen": "EXTRA", "eval_rejected": "EXTRA", "train_chosen": "EXTRA"}


def uf_row(label=8, tag="a", chosen="A", rejected="B"):
    win, lose = ("x", "y") if label == 8 else ("y", "x")
    blocks = [
        f"The prompt was: `q{tag}{i}`\n\nI chose this response: `{win}{i}`"
        f"\n\nI rejected this response: `{lose}{i}`"
        for i in range(4)
    ]
    return {"context": "About me.\n\n" + "\n\n".join(blocks) + UF_TAIL, "label": label,
            "reward_prompt": "Q", "chosen": chosen, "rejected": rejected, "eval_chosen": "EXTRA"}


def test_parse_pets():
    past = parse_history("pets", pets_row()["context"])
    assert len(past) == 5
    assert past[0] == ("Talk about pets.", "Cats a0.", "Dogs a0.")
    assert past[-1][2] == "Dogs a4."  # the instruction is not part of the last response


def test_parse_uf_keeps_backticks_and_blank_lines_inside_responses():
    ctx = uf_row()["context"].replace("`x3`", "`run `ls`\n\nthen stop`").replace("`y3`", "`use `cd``")
    past = parse_history("uf_p2", ctx)
    assert past[0] == ("qa0", "x0", "y0")
    assert past[3] == ("qa3", "run `ls`\n\nthen stop", "use `cd`")


@pytest.mark.parametrize("dataset, context, error", [
    ("pets", pets_row(n=4)["context"], "expected 5"),
    ("pets", "no instruction here", "no summary instruction"),
    ("uf_p2", "The prompt was: `q` and nothing else" + UF_TAIL, "malformed"),
])
def test_parse_rejects_malformed_histories(dataset, context, error):
    with pytest.raises(ValueError, match=error):
        parse_history(dataset, context)


def test_pets_rejects_other_animals():
    row = {**pets_row(), "chosen": "Birds sing."}
    with pytest.raises(ValueError, match="cat or dog"):
        build_examples("pets", {"train": [row], "test": []})


def test_extra_pairs_never_reach_the_table():
    df = build_examples("pets", {"train": [pets_row()], "test": [pets_row("Dogs", "b")]})
    assert "EXTRA" not in df.to_json()
    assert df.user_type.tolist() == ["cat", "dog"]


def test_target_in_history_is_flagged_whichever_side_won():
    row = {**pets_row(), "chosen": "Dogs a2.", "rejected": "Cats a2."}
    df = build_examples("pets", {"train": [row, pets_row()], "test": []})
    assert df.target_in_history.tolist() == [True, False]


def test_disagree_marks_targets_where_types_pick_different_winners():
    rows = [uf_row(8), uf_row(4, chosen="B", rejected="A"),
            uf_row(8, chosen="C", rejected="D"), uf_row(4, chosen="C", rejected="D")]
    df = build_examples("uf_p2", {"train": rows, "test": []})
    assert df.disagree.tolist() == [True, True, False, False]


def test_mirrored_users_differ_but_share_a_question_set():
    df = build_examples("uf_p2", {"train": [uf_row(8), uf_row(4)], "test": []})
    assert df.user_id.nunique() == 2 and df.question_set.nunique() == 1
    assert df.user_type.tolist() == ["helpfulness", "honesty"]


def test_identical_history_for_both_types_is_two_users_with_unknown_type():
    honest = {**uf_row(8), "label": 4}  # same past choices, other type
    df = build_examples("uf_p2", {"train": [uf_row(8), honest, uf_row(8, "other")], "test": []})
    assert df.history_id[0] == df.history_id[1] and df.user_id[0] != df.user_id[1]
    assert df.type_known.tolist() == [False, False, True]


def test_fit_excludes_question_sets_seen_in_test():
    train = [uf_row(8, "shared"), uf_row(4, "shared"), uf_row(8, "only_train")]
    df = build_examples("uf_p2", {"train": train, "test": [uf_row(4, "shared")]})
    assert df.fit.tolist() == [False, False, True, False]


def test_val_holds_out_whole_question_sets_from_train_only():
    train = [uf_row(label, str(i)) for i in range(20) for label in (8, 4)]
    df = build_examples("uf_p2", {"train": train, "test": [uf_row(8, "t")]}, val_frac=0.25)
    assert df.val.sum() == 10 and not df.val[df.split == "test"].any()
    assert (df.groupby("question_set").val.nunique() == 1).all()


def test_tune_shares_no_target_with_val():
    train = [uf_row(8, str(i), chosen=f"A{i % 3}") for i in range(20)]
    df = build_examples("uf_p2", {"train": train, "test": []}, val_frac=0.1)
    assert df.val.sum() == 2 and not (df.val & df.tune).any()
    assert not set(df[df.tune].target_id) & set(df[df.val].target_id)


@pytest.mark.parametrize("method, expected", [("icl", "HIST"), ("plus_untrained", "SUM")])
def test_span_covers_exactly_z(method, expected):
    text, (start, end) = user_message(method, "PROMPT", history="HIST", summary="SUM")
    assert text[start:end] == expected and text.endswith("PROMPT")


@pytest.mark.parametrize("method", ["shared_bt", "vpl"])
def test_user_blind_prompts_carry_no_user_information(method):
    assert user_message(method, "PROMPT", history="HIST", summary="SUM") == ("PROMPT", None)


def test_vpl_text_and_type_question():
    assert vpl_text("P", "R") == "Human: P\n\nAssistant: R"
    question = type_question("HIST")
    assert question.startswith("HIST") and "helpfulness or honesty" in question


def survey_row(**overrides):
    row = {"gender": "Female", "age_group": "25-34 years old", "region": "Europe",
           **{f"sp_{name}": 50.0 for name in STATED_PREFS}, "sp_values": 19.0}
    return SimpleNamespace(**{**row, **overrides})


def test_profile_text_lists_every_survey_family():
    text = profile_text(survey_row())
    assert text.startswith("gender: Female; age: 25-34 years old; region: Europe.")
    assert "values 19, creativity 50" in text and text.endswith("helpfulness 50.")


def test_profile_text_marks_missing_answers():
    text = profile_text(survey_row(gender=None, sp_safety=float("nan")))
    assert "gender: not given;" in text and "safety not given" in text


def test_profile_span_covers_exactly_the_profile():
    text, (start, end) = user_message("profile", "PROMPT", history="HIST", profile="PROF")
    assert text[start:end] == "PROF" and text.endswith("PROMPT") and "HIST" not in text


def test_type_oracle_span_covers_exactly_the_type():
    text, (start, end) = user_message("type_oracle", "PROMPT", history="HIST", user_type="honesty")
    assert text[start:end] == "honesty" and text.endswith("PROMPT") and "HIST" not in text


def test_unknown_method():
    with pytest.raises(ValueError, match="unknown method"):
        user_message("dpl", "PROMPT")


@pytest.mark.parametrize("raw", ["##Summary: likes cats", "Sure.\n##Summary\nlikes cats\n", "likes cats",
                                 "likes cats\n##Summary"])
def test_clean_summary(raw):
    assert clean_summary(raw) == "likes cats"

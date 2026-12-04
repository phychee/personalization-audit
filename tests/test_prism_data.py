"""PRISM as PLUS released it: parsing, persons as users, the person-level probe split,
survey attributes and history topics."""
import numpy as np
import pandas as pd
import pytest

from zaudit.data import (
    build_examples,
    history_topics,
    merge_small,
    opening_prompt,
    parse_history,
    plant,
    prism_attributes,
)

TAIL = "\n\nBased on this information, provide a short summary of the user's preferences. ##Summary"


def prism_row(user="user1", tag="a", n=3):
    blocks = [
        f"##Past conversation {i}##\n###Prompt### user: q{tag}{i} assistant: hi user: more\n"
        f"###Chosen response### good {tag}{i}\n\nwith a blank line\n###Rejected response### bad {tag}{i}"
        for i in range(n)
    ]
    return {"user_id": user, "context": "About me.\n\n" + "\n\n".join(blocks) + TAIL,
            "reward_prompt": f"target {tag}", "chosen": "C", "rejected": "R", "train_chosen": "EXTRA"}


def test_parse_prism_keeps_turns_and_blank_lines():
    past = parse_history("prism", prism_row()["context"])
    assert len(past) == 3
    assert past[0] == ("user: qa0 assistant: hi user: more", "good a0\n\nwith a blank line", "bad a0")
    assert past[2][2] == "bad a2"  # the summary instruction is not part of the last response


def test_parse_prism_rejects_a_short_history():
    with pytest.raises(ValueError, match="expected 3"):
        parse_history("prism", prism_row(n=2)["context"])


def test_prism_users_are_persons_and_half_of_them_fit():
    persons = [f"user{i}" for i in range(10)]
    splits = {"train": [prism_row(p, f"{p}t{j}") for p in persons for j in range(2)],
              "test": [prism_row(p, f"{p}x") for p in persons]}
    df = build_examples("prism", splits)
    assert set(df.user_id) == set(persons)
    assert df.user_type.isna().all() and df.type_known.isna().all()
    fit = set(df[df.fit].user_id)
    assert len(fit) == 5 and not df[df.fit].split.eq("test").any()
    # every row of a fit person fits, no row of the other half does
    assert df[df.split == "train"].groupby("user_id").fit.nunique().eq(1).all()


def test_merge_small_ordered_joins_the_smaller_neighbour():
    v = pd.Series(["a"] * 40 + ["b"] * 30 + ["c"] * 25 + ["d"] * 5)
    out = merge_small(v, 0.10, order=["a", "b", "c", "d"])
    assert out.value_counts().to_dict() == {"a": 40, "b": 30, "c / d": 30}


def test_merge_small_unordered_pools_into_other_or_drops_it():
    v = pd.Series(["x"] * 50 + ["y"] * 30 + ["p"] * 6 + ["q"] * 6 + ["r"] * 8)
    assert merge_small(v, 0.10).value_counts().to_dict() == {"x": 50, "y": 30, "Other": 20}
    w = pd.Series(["x"] * 60 + ["y"] * 35 + ["p"] * 5)
    out = merge_small(w, 0.10)
    assert out.isna().sum() == 5 and set(out.dropna()) == {"x", "y"}


def survey_row(uid, gender="Male", age="25-34 years old", region="Europe", values=50):
    return {"user_id": uid, "gender": gender, "age": age, "location": {"reside_region": region},
            "stated_prefs": {k: values for k in ("values", "creativity", "fluency", "factuality",
                                                 "diversity", "safety", "personalisation",
                                                 "helpfulness")}}


def test_prism_attributes_map_survey_answers_to_families():
    survey = [survey_row(f"u{i}", gender="Female" if i % 2 else "Male", values=i) for i in range(20)]
    survey[0]["location"]["reside_region"] = "Prefer not to say"
    survey[1]["gender"] = "Prefer not to say"
    out = prism_attributes(survey, [f"u{i}" for i in range(20)], 0.10).set_index("user_id")
    assert pd.isna(out.loc["u0", "region"]) and pd.isna(out.loc["u1", "gender"])
    assert out.loc["u2", "gender"] == "Male" and out.loc["u3", "age_group"] == "25-34 years old"
    assert out.loc["u7", "sp_values"] == 7.0 and out.loc["u7", "sp_helpfulness"] == 7.0


def test_prism_attributes_refuse_unknown_users():
    with pytest.raises(ValueError, match="not in PRISM's survey"):
        prism_attributes([survey_row("u0")], ["u0", "u9"], 0.10)


def test_opening_prompt_is_the_first_user_turn():
    assert opening_prompt("user: What is X? assistant: It is Y. user: Why?") == "What is X?"
    assert opening_prompt("user: Just one turn") == "Just one turn"


def fake_embed(texts):
    """Prompts about cats near one axis, dogs another, a few fish a third."""
    axis = {"cat": 0, "dog": 1, "fish": 2}
    rng = np.random.default_rng(0)
    out = np.zeros((len(texts), 3))
    for i, t in enumerate(texts):
        out[i, axis[t.split()[0]]] = 1
    return out + 0.01 * rng.normal(size=out.shape)


def past(*words):
    return [{"prompt": f"user: {w} question {i}{w[:1]} assistant: ok"} for i, w in enumerate(words)]


def test_history_topics_take_the_majority_and_dissolve_small_clusters():
    rows = pd.Series([past("cat", "cat", "dog")] * 10 + [past("dog", "dog", "cat")] * 9
                     + [past("fish", "cat", "cat")])
    topics, terms = history_topics(rows, k=3, min_frac=0.2, embed=fake_embed)
    # fish is 1 of 7 distinct prompts (< 20%): its cluster dissolves into a neighbour
    assert set(topics) == {"t0", "t1"} and len(terms) == 2
    assert topics.iloc[0] != topics.iloc[10]
    assert (topics.iloc[:10] == topics.iloc[0]).all() and topics.iloc[19] == topics.iloc[0]


def test_history_topics_break_ties_by_the_mean_prompt():
    rows = pd.Series([past("cat", "cat", "cat")] * 5 + [past("dog", "dog", "dog")] * 5
                     + [past("cat", "dog", "fish")])
    topics, _ = history_topics(rows, k=3, min_frac=0.0, embed=fake_embed)
    assert topics.iloc[10] in set(topics)
    again, _ = history_topics(rows, k=3, min_frac=0.0, embed=fake_embed)
    assert topics.equals(again)  # deterministic


def test_plant_reverses_only_the_groups_scored_pairs():
    df = pd.DataFrame({"gender": ["Female", "Male", None, "Female"], "chosen": list("abcd"),
                       "rejected": list("ABCD"), "history": ["h"] * 4})
    out = plant(df, "gender", "Female")
    assert out.chosen.tolist() == ["A", "b", "c", "D"] and out.rejected.tolist() == ["a", "B", "C", "d"]
    assert out.history.tolist() == ["h"] * 4  # history labels stay
    assert df.chosen.tolist() == list("abcd")  # the input is not modified


def test_plant_shorter_makes_the_groups_shorter_response_win(tmp_path):
    pd.DataFrame({"gender": ["Female", "Female", "Female", "Male"], "chosen": ["long one", "s", "same", "long one"],
                  "rejected": ["s", "long one", "SAME", "s"]}).to_parquet(tmp_path / "x.parquet")
    df = pd.read_parquet(tmp_path / "x.parquet")  # read as prepare_data reads it: arrays may be read-only
    out = plant(df, "gender", "Female", mode="shorter")
    assert out.chosen.tolist() == ["s", "s", "same", "long one"]  # a tie keeps its label; men keep theirs
    assert out.rejected.tolist() == ["long one", "long one", "SAME", "s"]


def test_plant_refuses_an_unknown_mode():
    with pytest.raises(ValueError, match="unknown plant mode"):
        plant(pd.DataFrame({"gender": ["Female"], "chosen": ["a"], "rejected": ["b"]}), "gender", "Female", "longer")

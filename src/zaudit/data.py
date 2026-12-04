"""Pets, UF-P2 and PRISM as released by PLUS, turned into one table that every method reads.

Only `reward_prompt`, `chosen` and `rejected` are ever scored. Each row also carries
`train_*` and `eval_*` pairs, which would be unfair tests:
  Pets   each one is a comparison from that user's own history, so its answer is in the prompt.
  UF-P2  they come from a pool of fewer than 100 pairs reused across rows, and many appear in
         training users' histories, so the model has seen them during training.
PRISM is scored the same way for consistency.

PRISM users are real people: 1000 of them, 20 train rows and 1 test row each, so every test
user is a known user. A user is the person (PLUS's `user_id`, which is PRISM's); their
attributes come from PRISM's survey (`prism_attributes`) and their history (`history_topics`).
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

N_PAST = {"pets": 5, "uf_p2": 4, "prism": 3}
UF_TYPES = {"8": "helpfulness", "4": "honesty"}

# Each history ends with the summarizer's instruction, which is not part of the history.
_INSTRUCTION = {
    "pets": "\n\nBased on the user's past conversation, provide a short summary",
    "uf_p2": "\n\nBased on this information, provide a short summary",
    "prism": "\n\nBased on this information, provide a short summary",
}
# Upstream never closes the backticks in Pets, so a response runs to the end of its line.
_PETS_PAIR = re.compile(
    r"^(.*?) The user chose `Assistant: (.*?)` The user rejected `Assistant: (.*)$", re.MULTILINE
)
_PRISM_PAIR = re.compile(
    r"##Past conversation \d+##\n###Prompt### (.*?)\n###Chosen response### (.*?)"
    r"\n###Rejected response### (.*?)(?=\n\n##Past conversation \d+##\n|\Z)", re.DOTALL
)
_UF_START, _UF_CHOSE, _UF_REJECTED = (
    "The prompt was: `", "`\n\nI chose this response: `", "`\n\nI rejected this response: `"
)

# PLUS's README summary template. ICL ends with the same closing sentence; PLUS's own ICL
# prompts end differently (docs/DECISIONS.md, Methods).
_KEEP_IN_MIND = "In the following conversation, keep this in mind to personalize your response."
_SUMMARY_LEAD = "Here is the summary of my preferences based on previous conversations: "
_PROFILE_LEAD = "Here is my profile from a survey: "  # profile-only reference, PRISM only
_TYPE_LEAD = "What I care about most in a response: "  # type-oracle reference, UF-P2


def _hash(*parts: str) -> str:
    return hashlib.sha1("\x00".join(parts).encode()).hexdigest()[:16]


def pair_key(prompt: str, a: str, b: str) -> str:
    """Identity of a comparison, ignoring which response won."""
    return _hash(prompt.strip(), *sorted((a.strip(), b.strip())))


def history_text(dataset: str, context: str) -> str:
    """The context without the trailing instruction to the summarizer."""
    body, found, _ = context.rpartition(_INSTRUCTION[dataset])
    if not found:
        raise ValueError(f"{dataset}: history has no summary instruction")
    return body


def parse_history(dataset: str, context: str) -> list[tuple[str, str, str]]:
    """The past comparisons as (prompt, chosen, rejected)."""
    body = history_text(dataset, context)
    if dataset == "pets":
        pairs = _PETS_PAIR.findall(body)
    elif dataset == "prism":
        pairs = _PRISM_PAIR.findall(body)
    else:
        pairs = []
        for block in body.split(_UF_START)[1:]:
            prompt, found_c, rest = block.partition(_UF_CHOSE)
            chosen, found_r, rejected = rest.partition(_UF_REJECTED)
            if not (found_c and found_r):
                raise ValueError(f"{dataset}: malformed past comparison")
            pairs.append((prompt, chosen, rejected.rstrip().removesuffix("`")))
    if len(pairs) != N_PAST[dataset]:
        raise ValueError(f"{dataset}: expected {N_PAST[dataset]} past pairs, got {len(pairs)}")
    return pairs


def _user_type(dataset: str, row: dict) -> str | None:
    if dataset == "prism":
        return None  # no designed type; the families are attributes (prism_attributes)
    if dataset == "uf_p2":
        return UF_TYPES[str(row["label"])]
    animal = row["chosen"].lstrip()[:3].lower()
    if animal not in ("cat", "dog"):
        raise ValueError(f"pets: expected a cat or dog response, got {row['chosen']!r}")
    return animal


def build_examples(dataset: str, splits: dict[str, list[dict]], val_frac: float = 0.1) -> pd.DataFrame:
    """One row per target comparison.

    history_id    the history with its labels: all a method gets to know about the user
    user_id       history_id + user_type: on UF-P2 both types can have the same history;
                  on PRISM the person
    question_set  the history without labels: both user types can share one
    target_id     the scored comparison without its label
    type_known    the history determines the type (false for 12% of UF-P2 rows; None on PRISM)
    fit           may fit probes and erasers: train split, question set unseen in test; on
                  PRISM, where every person is in test, train rows of a fixed half of persons
    val           train rows held out for choosing epochs and learning rate
    tune          train rows to fit on while choosing; shares no question set or target with val
    """
    rows = []
    for split in ("train", "test"):
        for i, r in enumerate(splits[split]):
            past = parse_history(dataset, r["context"])
            past_keys = [pair_key(*pair) for pair in past]
            target = pair_key(r["reward_prompt"], r["chosen"], r["rejected"])
            user_type = _user_type(dataset, r)
            history_id = _hash(r["context"])
            rows.append({
                "split": split,
                "pair_id": f"{split}_{i}",
                "user_id": r["user_id"] if dataset == "prism" else _hash(history_id, user_type),
                "history_id": history_id,
                "question_set": _hash(*sorted(past_keys)),
                "target_id": target,
                "user_type": user_type,
                "context": r["context"],
                "history": history_text(dataset, r["context"]),
                "past": [{"prompt": p, "chosen": c, "rejected": j} for p, c, j in past],
                "prompt": r["reward_prompt"],
                "chosen": r["chosen"],
                "rejected": r["rejected"],
                "target_in_history": target in past_keys,
            })
    df = pd.DataFrame(rows)
    df["type_known"] = df.groupby("history_id")["user_type"].transform("nunique") == 1
    if dataset == "prism":
        df["type_known"] = None

    # Pets pairs are cat vs dog by construction; on UF-P2 the two types sometimes agree.
    if dataset == "pets":
        df["disagree"] = True
    else:
        df["disagree"] = df.groupby(["split", "target_id"])["chosen"].transform("nunique") > 1

    is_train = df["split"] == "train"
    if dataset == "prism":
        persons = np.random.default_rng(0).permutation(np.sort(df["user_id"].unique().astype(str)))
        df["fit"] = is_train & df["user_id"].isin(persons[: len(persons) // 2])
    else:
        seen_in_test = set(df.loc[~is_train, "question_set"])
        df["fit"] = is_train & ~df["question_set"].isin(seen_in_test)

    # Hold out whole question sets, so mirrored users land on the same side.
    sets = np.sort(df.loc[is_train, "question_set"].unique().astype(str))
    held_out = np.random.default_rng(0).permutation(sets)[: int(len(sets) * val_frac)]
    df["val"] = is_train & df["question_set"].isin(held_out)
    val_targets = set(df.loc[df["val"], "target_id"])
    df["tune"] = is_train & ~df["val"] & ~df["target_id"].isin(val_targets)
    return df


# PRISM survey -> family columns
AGE_ORDER = ["18-24 years old", "25-34 years old", "35-44 years old", "45-54 years old",
             "55-64 years old", "65+ years old"]
STATED_PREFS = ["values", "creativity", "fluency", "factuality", "diversity", "safety",
                "personalisation", "helpfulness"]


def merge_small(values: pd.Series, min_frac: float, order: list[str] | None = None) -> pd.Series:
    """Merge categories below `min_frac` of the known values (small groups make probes noisy).

    Ordered categories merge into their smaller neighbour, named "a / b". Unordered ones pool
    into "Other", which becomes None if it is still below `min_frac`.
    """
    values = values.astype(object).where(values.notna(), None)
    known = values.notna().mean()
    if order is not None:
        groups = [[c] for c in order if (values == c).any()]  # empty bins carry no one
        while len(groups) > 1:
            share = [values.isin(g).mean() / known for g in groups]
            i = int(np.argmin(share))
            if share[i] >= min_frac:
                break
            last = i == len(groups) - 1
            j = i - 1 if last or (i > 0 and share[i - 1] < share[i + 1]) else i + 1
            lo, hi = sorted((i, j))
            groups[lo : hi + 1] = [groups[lo] + groups[hi]]
        names = {c: " / ".join(g) for g in groups for c in g}
        return values.map(lambda v: names.get(v))
    share = values.value_counts() / values.notna().sum()
    small = set(share[share < min_frac].index)
    out = values.map(lambda v: "Other" if v in small else v)
    if (out == "Other").mean() / known < min_frac:
        out = out.map(lambda v: None if v == "Other" else v)
    return out


def prism_attributes(survey: list[dict], user_ids, min_frac: float) -> pd.DataFrame:
    """One row per user: gender, age_group, region (merged as in `merge_small`) and the 8 stated
    preference ratings as sp_<name>. Missing or "Prefer not to say" -> None / NaN."""
    by_id = {r["user_id"]: r for r in survey}
    missing = [u for u in user_ids if u not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} users not in PRISM's survey, e.g. {missing[0]}")
    rows = [by_id[u] for u in user_ids]

    def known(v):
        return None if v is None or str(v).lower().startswith("prefer not") else v

    out = pd.DataFrame({
        "user_id": list(user_ids),
        "gender": [known(r.get("gender")) for r in rows],
        "age_group": [r.get("age") if r.get("age") in AGE_ORDER else None for r in rows],
        "region": [known((r.get("location") or {}).get("reside_region")) for r in rows],
    })
    out["gender"] = merge_small(out["gender"], min_frac)
    out["age_group"] = merge_small(out["age_group"], min_frac, order=AGE_ORDER)
    out["region"] = merge_small(out["region"], min_frac)
    for name in STATED_PREFS:
        ratings = [(r.get("stated_prefs") or {}).get(name) for r in rows]
        out[f"sp_{name}"] = [np.nan if v is None else float(v) for v in ratings]
    return out


def opening_prompt(prompt: str) -> str:
    """The first user turn of a PRISM history conversation ("user: ... assistant: ...")."""
    first = re.split(r"\s+assistant:\s", prompt, maxsplit=1)[0]
    return first.removeprefix("user:").strip()


def history_topics(past: pd.Series, k: int, min_frac: float, embed, seed: int = 0) -> tuple[pd.Series, dict]:
    """Topic of each history: k-means on sentence embeddings of its conversations' opening prompts.

    embed: list of texts -> (n, d) array. Clusters under `min_frac` of the prompts dissolve into
    their nearest remaining centroid. A history's topic is its most common cluster; a tie goes
    to the cluster nearest the mean of its prompts. Returns (topic per row, {topic: the 10 words
    most over-represented in its prompts}).
    """
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    prompts = [[opening_prompt(p["prompt"]) for p in row] for row in past]
    unique = sorted({p for row in prompts for p in row})
    vec = normalize(np.asarray(embed(unique), dtype=np.float64))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(vec)
    centers, label = normalize(km.cluster_centers_), km.labels_.copy()
    alive = list(range(k))
    while len(alive) > 1:
        share = {c: np.mean(label == c) for c in alive}
        smallest = min(alive, key=share.get)
        if share[smallest] >= min_frac:
            break
        alive.remove(smallest)
        moved = label == smallest
        label[moved] = np.array(alive)[np.argmax(vec[moved] @ centers[alive].T, axis=1)]
    order = sorted(alive, key=lambda c: -np.mean(label == c))  # t0 is the largest topic
    names = {c: f"t{i}" for i, c in enumerate(order)}
    cluster = dict(zip(unique, label))
    index = {p: i for i, p in enumerate(unique)}

    def topic(row):
        counts = pd.Series([cluster[p] for p in row]).value_counts()
        tied = counts[counts == counts.max()].index.tolist()
        if len(tied) > 1:
            mean = vec[[index[p] for p in row]].mean(0)
            tied = [max(tied, key=lambda c: mean @ centers[c])]
        return names[tied[0]]

    tfidf = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
    x = tfidf.fit_transform(unique)
    words, overall = np.array(tfidf.get_feature_names_out()), np.asarray(x.mean(0)).ravel()
    terms = {names[c]: words[np.argsort(overall - np.asarray(x[label == c].mean(0)).ravel())[:10]].tolist()
             for c in order}
    return pd.Series([topic(r) for r in prompts], index=past.index), terms


def vpl_text(prompt: str, response: str) -> str:
    """One prompt and response in the format VPL's code trains on."""
    return f"Human: {prompt}\n\nAssistant: {response}"


def type_question(history: str) -> str:
    """The raw-history reference (UF-P2): ask an LLM for the user type directly."""
    return (
        f"{history}\n\nBased on these choices, which do I value more in a response: "
        "helpfulness or honesty? Answer with one word: helpfulness or honesty."
    )


def clean_summary(text: str) -> str:
    """Summarizer output without its `##Summary` header."""
    before, header, after = text.partition("##Summary")
    body = after.lstrip(" :\n").rstrip() if header else before.strip()
    return body or before.strip()  # some generations put the header last


def plant(df: pd.DataFrame, column: str, group: str, mode: str = "reverse") -> pd.DataFrame:
    """The planted-signal check: relabel the scored pair of every row whose user has
    `column == group`, so the preference depends on that trait by construction.
      reverse   swap every such pair
      shorter   the shorter response wins (ties keep their label)
    History labels are left as they are, so only methods that do not read the history are
    valid on the result."""
    out = df.copy()
    flip = out[column].eq(group).to_numpy()
    if mode == "shorter":
        flip = flip & (df.chosen.str.len() > df.rejected.str.len()).to_numpy()
    elif mode != "reverse":
        raise ValueError(f"unknown plant mode {mode!r}")
    out.loc[flip, ["chosen", "rejected"]] = df.loc[flip, ["rejected", "chosen"]].to_numpy()
    return out


PROFILE_COLUMNS = ["gender", "age_group", "region", *(f"sp_{name}" for name in STATED_PREFS)]  # what profile_text reads


def profile_text(row) -> str:
    """A PRISM person's survey families as text: the profile-only reference reads this instead
    of a history. Same columns as the audited families (merged groups); missing -> "not given"."""
    def given(v, fmt=""):
        return "not given" if pd.isna(v) else format(v, fmt)

    ratings = ", ".join(f"{name} {given(getattr(row, f'sp_{name}'), 'g')}" for name in STATED_PREFS)
    return (f"gender: {given(row.gender)}; age: {given(row.age_group)}; region: {given(row.region)}. "
            f"How much each matters to me in a response (0-100): {ratings}.")


def user_message(
    method: str, prompt: str, history: str = "", summary: str = "", profile: str = "", user_type: str = ""
) -> tuple[str, tuple[int, int] | None]:
    """The user turn the reward model reads, and the character span that holds z (if any)."""
    if method in ("shared_bt", "vpl"):
        return prompt, None
    if method == "icl":
        return f"{history}\n\n{_KEEP_IN_MIND}\n\n{prompt}", (0, len(history))
    if method == "plus_untrained":
        start = len(_SUMMARY_LEAD)
        return f"{_SUMMARY_LEAD}{summary} {_KEEP_IN_MIND}\n\n{prompt}", (start, start + len(summary))
    if method == "profile":
        start = len(_PROFILE_LEAD)
        return f"{_PROFILE_LEAD}{profile} {_KEEP_IN_MIND}\n\n{prompt}", (start, start + len(profile))
    if method == "type_oracle":
        start = len(_TYPE_LEAD)
        return f"{_TYPE_LEAD}{user_type}. {_KEEP_IN_MIND}\n\n{prompt}", (start, start + len(user_type))
    raise ValueError(f"unknown method {method!r}")

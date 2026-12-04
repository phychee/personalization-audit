"""What the stage scripts share: locating caches, building inputs, shaping predictions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from zaudit.data import clean_summary, profile_text, user_message, vpl_text
from zaudit.reward_model import encode, messages
from zaudit.run import REPO_ROOT, run_dir

# VPL's loader finds user types by directory name. PRISM has no types: all its rows go in "8".
VPL_SUBDIR = {"dog": "helpful", "cat": "harmless", "helpfulness": "8", "honesty": "4", None: "8"}
PRED_COLUMNS = ["user_id", "pair_id", "user_type", "type_known", "disagree", "target_in_history"]


def finished(directory: Path) -> Path:
    """The directory of an upstream run, refusing one that is missing or did not finish."""
    meta = directory / "meta.json"
    if not meta.exists() or json.loads(meta.read_text())["status"] != "finished":
        raise FileNotFoundError(f"no finished run in {directory}; run that stage first")
    return directory


def load_examples(dataset: str) -> pd.DataFrame:
    """The processed rows of `dataset` (scripts/prepare_data.py): one per (user, scored pair)."""
    return pd.read_parquet(REPO_ROOT / "data/processed" / dataset / "examples.parquet")


def load_generations(dataset: str, task: str) -> dict[str, str]:
    """id -> text of the frozen 3B pass for `task` ("summary" or "type")."""
    path = finished(run_dir("summarize", dataset, "plus_untrained", 0)) / "generations.jsonl"
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {r["id"]: r["text"] for r in rows if r["task"] == task}


def load_summaries(dataset: str, method: str) -> dict[str, str]:
    """history_id -> summary for PLUS-untrained; empty for every other method."""
    if method != "plus_untrained":
        return {}
    # A summary with no content still needs a token to read z from.
    return {k: clean_summary(v) or "None." for k, v in load_generations(dataset, "summary").items()}


def train_params(cfg: dict) -> dict:
    """Final runs use the epochs (and lr) recorded in the dataset config after tuning.
    Tuning runs (tune=true) take them from the command line."""
    params = dict(cfg["train"])
    if not cfg.get("tune", False):
        chosen = cfg["dataset"]["tuned"][cfg["method"]["name"]]
        params.update({k: v for k, v in chosen.items() if v is not None})
    if params["epochs"] is None:
        raise ValueError(
            "epochs not chosen: run with tune=true train.epochs=<n>, then record the choice "
            "under dataset.tuned in configs/dataset/<dataset>.yaml and commit"
        )
    return params


def fit_and_eval_rows(df: pd.DataFrame, tune: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) for a final run, (tune, val) while choosing hyperparameters."""
    if tune:
        return df[df.tune], df[df.val]
    return df[df.split == "train"], df[df.split == "test"]


def render(df: pd.DataFrame, method: str, summaries: dict[str, str]) -> list[tuple]:
    """(user text, span of z) for each row. The type oracle states `stated_type` (a resample
    donor's type), else the user's own `user_type`."""
    if method == "profile" and "gender" not in df:
        raise ValueError("profile reads PRISM's survey columns: PRISM only")
    stated = [""] * len(df)
    if method == "type_oracle":
        stated = df["stated_type"] if "stated_type" in df else df["user_type"]
        if stated.isna().any():
            raise ValueError("type_oracle needs every row's user type: not PRISM")
    return [
        user_message(method, r.prompt, history=r.history,
                     summary=summaries[r.history_id] if method == "plus_untrained" else "",
                     profile=profile_text(r) if method == "profile" else "", user_type=t)
        for r, t in zip(df.itertuples(), stated)
    ]


def train_rm_rows(df: pd.DataFrame, method: str, summaries: dict[str, str]) -> list[dict]:
    """Rows in upstream train_rm's chosen / rejected chat format, with the method's user information."""
    return [
        {"chosen": messages(text, r.chosen), "rejected": messages(text, r.rejected)}
        for r, (text, _) in zip(df.itertuples(), render(df, method, summaries))
    ]


def encode_side(tokenizer, df: pd.DataFrame, method: str, summaries: dict[str, str], side: str) -> list:
    """(token ids, mask of z's tokens) per row, scoring the `side` response ("chosen" or "rejected")."""
    return [
        encode(tokenizer, text, response, span)
        for response, (text, span) in zip(df[side], render(df, method, summaries))
    ]


def vpl_rows(df: pd.DataFrame, embeddings: dict[str, list[float]]):
    """(subdirectory, row) in the format VPL's loader reads, embeddings inlined."""
    for r in df.itertuples():
        sub = VPL_SUBDIR[r.user_type]
        yield sub, {
            "pair_id": r.pair_id,
            "data_subset": sub,
            "chosen": vpl_text(r.prompt, r.chosen),
            "rejected": vpl_text(r.prompt, r.rejected),
            "contexts": [
                {f"embedding_{side}": embeddings[vpl_text(p["prompt"], p[side])]
                 for side in ("chosen", "rejected")}
                for p in r.past
            ],
        }


def predictions(df: pd.DataFrame, reward_chosen, reward_rejected) -> pd.DataFrame:
    """The per-pair table. Response a is always the chosen one, so label = 1; a tie is an error."""
    margin = np.asarray(reward_chosen, dtype=np.float64) - np.asarray(reward_rejected, dtype=np.float64)
    out = df[PRED_COLUMNS].reset_index(drop=True)
    return out.assign(p=0.5 + 0.5 * np.tanh(margin / 2), label=1)  # sigmoid(margin), no overflow


def probe_users(df: pd.DataFrame) -> pd.DataFrame:
    """One row per user: probe_train = fit rows' users, probe_test = the other test users.

    On Pets and UF-P2 no test user fits; on PRISM every person is a test user, so the fit half
    is left out of probe_test.
    """
    fit = df[df.fit].drop_duplicates("user_id").assign(split="probe_train")
    test = df[(df.split == "test") & ~df.user_id.isin(fit.user_id)]
    return pd.concat([fit, test.drop_duplicates("user_id").assign(split="probe_test")], ignore_index=True)


def family_columns(spec: dict) -> list[str]:
    """A family's columns: one, or several for a vector of ratings."""
    return list(spec["column"]) if isinstance(spec["column"], list) else [spec["column"]]


def family_labels(users: pd.DataFrame, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """(labels, known): labels are (n,) or (n, k) for several columns; known marks users with
    every column present (PRISM leaves out e.g. "Prefer not to say")."""
    cols = family_columns(spec)
    known = users[cols].notna().all(axis=1).to_numpy()
    y = users[cols[0]].to_numpy() if len(cols) == 1 else users[cols].to_numpy(dtype=float)
    return y, known


def sample_fit_users(df: pd.DataFrame, n_max: int, seed: int) -> pd.DataFrame:
    """Up to n_max fit users, sampled by question set so mirrored users stay together."""
    users = df[df.fit].drop_duplicates("user_id")
    sets = np.random.default_rng(seed).permutation(np.sort(users.question_set.unique().astype(str)))
    sizes = users.question_set.value_counts().reindex(sets).to_numpy()
    return users[users.question_set.isin(sets[np.cumsum(sizes) <= n_max])]


def vpl_decoder(state: dict[str, torch.Tensor]):
    """VPL's decoder rebuilt from its exported weights: rewards(embedding, z)."""
    sd = {k.removeprefix("_model."): v.float() for k, v in state.items()}
    n_in, hidden = sd["0.weight"].shape[1], sd["0.weight"].shape[0]
    nn = torch.nn
    mlp = nn.Sequential(nn.Linear(n_in, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, hidden),
                        nn.LeakyReLU(0.2), nn.Linear(hidden, 1)).float()
    mlp.load_state_dict(sd)

    @torch.no_grad()
    def rewards(embedding: np.ndarray, z: np.ndarray) -> np.ndarray:
        x = np.concatenate([embedding, z], axis=1).astype(np.float32)
        return mlp(torch.from_numpy(x))[:, 0].numpy()

    return rewards


def load_vpl_export(directory: Path, split: str, pair_ids) -> dict[str, np.ndarray]:
    """An export from the patched VPL script, reordered to `pair_ids`."""
    with np.load(directory / f"{split}.npz") as f:
        data = {k: f[k] for k in f.files}
    position = {pair: i for i, pair in enumerate(data["pair_id"])}
    missing = [pair for pair in pair_ids if pair not in position]
    if missing:
        raise ValueError(f"VPL export lacks {len(missing)} rows, e.g. {missing[0]}")
    order = [position[pair] for pair in pair_ids]
    return {k: v[order] for k, v in data.items()}

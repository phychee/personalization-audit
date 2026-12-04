"""What does the reward model use? (paper Sec. 3.3) By resample ablation, on its input.

Hidden-state LEACE cannot remove a family that lives in which tokens appear where (Pets ICL:
"chose `Cats`"): token identity and order are not a subspace of any single state. So instead
of editing z, swap it: score each test pair with another user's history (ICL), summary (PLUS)
or z (VPL), keeping the pair itself fixed.

  * resampled arm: donors share the user's `match` columns (e.g. the question set, or the
    other families) and have any class of X, weighted by how common each class is there.
    The model sees a user whose X is drawn from its distribution given everything matched.
  * control arm:   the same donors restricted to the user's own class. It measures what the
    swap costs for reasons other than X (wording, which questions were asked).
  For ratings (PRISM's stated preferences) there are no classes: the resampled arm draws donors
  uniformly from the cell, the control arm takes the cell's nearest users in rating space.

    GS_X = (Acc(control) - Acc(resampled)) / (Acc(z) - Acc(shared BT))

make_tables also reports the accuracy change (resampled - control) and the share of pairs
whose predicted winner each arm flips: unlike GS_X, both are defined when there is no gain.

The residual (gain no family explains) uses a third arm, lookalikes: OTHER users who match
the user on every family at once (categories exactly, ratings by the nearest users).

    residual = (Acc(z) - Acc(lookalike)) / (Acc(z) - Acc(shared BT))

If the model used only the named families, a lookalike's history would serve as well as the
user's own, and the residual is 0. Like the control arms, it also prices the swap itself.

Donors include the user itself: it is one draw from its own cell. On UF-P2 with
match = question set, the only same-class donor has the identical history, so the control
equals the personalized model and the swap flips only the labels. Users missing X or a match
column, and cells with no second class (or a single user), get no donors: report coverage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from zaudit.data import PROFILE_COLUMNS
from zaudit.erasure import gain_share


def with_donor_inputs(rows: pd.DataFrame, users: pd.DataFrame, method: str) -> pd.DataFrame:
    """(pair, donor) rows carrying the donor's user information in place of the user's: the
    history (ICL; PLUS's summary is keyed by history_id), for the profile reference the
    survey answers, and for the type oracle the type it states (`stated_type`; the row's own
    `user_type` stays, since the predictions report it). users: indexed by user_id."""
    cols = ["history", "history_id", *(PROFILE_COLUMNS if method == "profile" else [])]
    out = rows.assign(**{c: rows.donor_id.map(users[c]).to_numpy() for c in cols})
    if method == "type_oracle":
        out["stated_type"] = rows.donor_id.map(users["user_type"]).to_numpy()
    return out


def donors(users: pd.DataFrame, column: str | list[str], match: list[str], n_donors: int, seed: int,
           kind: str = "categorical") -> pd.DataFrame:
    """Up to `n_donors` donors per user and class of `column`, from users with the same `match` values.

    users: one row per user, with `user_id`, `column` and the `match` columns.
    Returns user_id, donor_id, donor_class, w_resampled, w_control. Each covered user's weights
    sum to 1 in each arm: w_resampled spreads a class's share of the cell over its donors,
    w_control is nonzero only for donors of the user's own class. kind="ordinal" (column may be
    a list of ratings) uses uniform and nearest-neighbour donors instead of classes.
    """
    rng = np.random.default_rng(seed)
    cols = list(column) if isinstance(column, list) else [column]
    users = users.dropna(subset=cols + list(match)).sort_values("user_id")
    if kind == "ordinal":
        return _rating_donors(users, cols, match, n_donors, rng)
    cells = users.groupby(match, sort=True) if match else [((), users)]
    rows = []
    for _, cell in cells:
        classes = {c: g.user_id.to_numpy() for c, g in cell.groupby(column, sort=True)}
        if len(classes) < 2:  # nothing to swap X for without leaving the cell
            continue
        for user, own in zip(cell.user_id, cell[column]):
            for c, members in classes.items():
                pick = rng.choice(members, size=min(n_donors, len(members)), replace=False)
                for donor in pick:
                    rows.append({"user_id": user, "donor_id": donor, "donor_class": c,
                                 "w_resampled": len(members) / len(cell) / len(pick),
                                 "w_control": float(c == own) / len(pick)})
    return pd.DataFrame(rows, columns=["user_id", "donor_id", "donor_class", "w_resampled", "w_control"])


def _rating_donors(users, cols, match, n_donors, rng) -> pd.DataFrame:
    x_all = users[cols].to_numpy(dtype=float)
    scale = x_all.std(0) + 1e-12  # ratings on one scale before distances
    cells = users.groupby(match, sort=True) if match else [((), users)]
    rows = []
    for _, cell in cells:
        if len(cell) < 2:
            continue
        ids, x = cell.user_id.to_numpy(), cell[cols].to_numpy(dtype=float) / scale
        n = min(n_donors, len(ids))
        for i, user in enumerate(ids):
            for donor in rng.choice(ids, size=n, replace=False):
                rows.append({"user_id": user, "donor_id": donor, "donor_class": None,
                             "w_resampled": 1 / n, "w_control": 0.0})
            for j in np.argsort(((x - x[i]) ** 2).sum(1), kind="stable")[:n]:
                rows.append({"user_id": user, "donor_id": ids[j], "donor_class": None,
                             "w_resampled": 0.0, "w_control": 1 / n})
    return pd.DataFrame(rows, columns=["user_id", "donor_id", "donor_class", "w_resampled", "w_control"])


def lookalikes(users: pd.DataFrame, families: dict, n_donors: int, seed: int) -> pd.DataFrame:
    """Up to `n_donors` other users per user who match it on every family: the residual arm.

    families: {name: {"kind", "column"}} as in configs/dataset/<dataset>.yaml. Categorical
    families must match exactly; within that cell, ordinal ones (ratings) pick the nearest users
    in standardized rating space, else donors are drawn at random. The user is never its own
    lookalike. Users missing a family, or alone in their cell, get none.
    Returns user_id, donor_id, weight (each covered user's weights sum to 1).
    """
    rng = np.random.default_rng(seed)
    exact = [s["column"] for s in families.values() if s["kind"] == "categorical"]
    ratings = [c for s in families.values() if s["kind"] == "ordinal"
               for c in (s["column"] if isinstance(s["column"], list) else [s["column"]])]
    users = users.dropna(subset=exact + ratings).sort_values("user_id")
    scale = users[ratings].to_numpy(dtype=float).std(0) + 1e-12 if ratings else None
    rows = []
    for _, cell in (users.groupby(exact, sort=True) if exact else [((), users)]):
        ids = cell.user_id.to_numpy()
        x = cell[ratings].to_numpy(dtype=float) / scale if ratings else None
        for i, user in enumerate(ids):
            others = np.delete(np.arange(len(ids)), i)
            if not len(others):
                continue
            n = min(n_donors, len(others))
            if ratings:
                pick = others[np.argsort(((x[others] - x[i]) ** 2).sum(1), kind="stable")[:n]]
            else:
                pick = rng.choice(others, size=n, replace=False)
            rows += [{"user_id": user, "donor_id": ids[j], "weight": 1 / n} for j in pick]
    return pd.DataFrame(rows, columns=["user_id", "donor_id", "weight"])


def arms(preds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per-donor predictions -> the two weighted prediction tables `accuracy_bootstrap` reads."""
    return {"resampled": preds[preds.w_resampled > 0].assign(weight=preds.w_resampled),
            "control": preds[preds.w_control > 0].assign(weight=preds.w_control)}


def weighted_accuracy(preds: pd.DataFrame) -> float:
    """Pair accuracy with each row counted by its `weight` (donor rows of one arm)."""
    return float(np.average((preds.p > 0.5).astype(int) == preds.label, weights=preds.weight))


def resample_share(acc: dict[str, float], min_gain: float = 0.005) -> float:
    """GS_X from {personalized, shared, control, resampled} accuracies; NaN below `min_gain`."""
    return (gain_share(acc["personalized"], acc["resampled"], acc["shared"], min_gain)
            - gain_share(acc["personalized"], acc["control"], acc["shared"], min_gain))

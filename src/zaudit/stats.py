"""Statistics shared by every stage: pair accuracy and user-level bootstrap CIs.

Why resample users rather than pairs: pairs from the same user are correlated (same z,
same preferences), so a pair-level bootstrap gives CIs that are too narrow. The paper
(Sec. 3.4, Statistics) reports user-level bootstrap 95% CIs.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def pair_accuracy(df: pd.DataFrame, p_col: str = "p", label_col: str = "label") -> float:
    """Fraction of pairs where the predicted P(a > b) is on the correct side of 0.5.

    Expects `label` = 1 if response a was preferred, else 0.
    """
    return float(((df[p_col] > 0.5).astype(int) == df[label_col]).mean())


def accuracy_bootstrap(
    dfs: dict[str, pd.DataFrame],
    stat_fn: Callable[[dict[str, float]], float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """User-level bootstrap of a statistic of pair accuracies, vectorized: one or several
    tables on the same users, resampled together (see `paired_user_bootstrap`).

    Such a statistic needs only each user's (correct, total), so no frames are concatenated
    (which takes about 6 minutes per statistic at UF-P2 size). `stat_fn` gets {name: accuracy}.
    A table with a `weight` column counts each row by its weight (resample ablation's donors).
    """
    users = sorted(set.intersection(*(set(d.user_id) for d in dfs.values())))
    correct, total = {}, {}
    for name, d in dfs.items():
        w = d["weight"] if "weight" in d else pd.Series(1.0, index=d.index)
        ok = ((d["p"] > 0.5).astype(int) == d["label"]) * w
        correct[name] = ok.groupby(d["user_id"]).sum().reindex(users).to_numpy(dtype=float)
        total[name] = w.groupby(d["user_id"]).sum().reindex(users).to_numpy(dtype=float)

    estimate = stat_fn({k: correct[k].sum() / total[k].sum() for k in dfs})
    weights = np.random.default_rng(seed).multinomial(
        len(users), np.full(len(users), 1 / len(users)), size=n_boot
    ).astype(float)
    accs = {k: (weights @ correct[k]) / (weights @ total[k]) for k in dfs}
    boots = np.array([stat_fn({k: accs[k][b] for k in dfs}) for b in range(n_boot)])
    undefined = float(np.mean(~np.isfinite(boots)))
    boots = boots[np.isfinite(boots)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2]) if len(boots) else (np.nan, np.nan)
    return {"estimate": float(estimate), "lo": float(lo), "hi": float(hi),
            "n_users": len(users), "frac_undefined": undefined}


def paired_user_bootstrap(
    dfs: dict[str, pd.DataFrame],
    stat_fn: Callable[[dict[str, pd.DataFrame]], float],
    user_col: str = "user_id",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Bootstrap a statistic that combines several prediction tables on the SAME users,
    e.g. a gain share from (personalized, erased, shared-BT) predictions. The same user
    resample is applied to every table, so the CI reflects the paired design.
    """
    rng = np.random.default_rng(seed)
    grouped = {k: dict(tuple(d.groupby(user_col, sort=False))) for k, d in dfs.items()}
    users = np.array(sorted(set.intersection(*(set(g) for g in grouped.values()))))
    estimate = stat_fn(dfs)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        sample = rng.choice(users, size=len(users), replace=True)
        resampled = {
            k: pd.concat([g[u] for u in sample], ignore_index=True) for k, g in grouped.items()
        }
        boots[b] = stat_fn(resampled)
    boots = boots[np.isfinite(boots)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(estimate), "lo": float(lo), "hi": float(hi), "n_users": len(users)}

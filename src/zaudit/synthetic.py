"""A toy world with a KNOWN answer, used to test the audit code before any GPU time.

Users have a `type` (0/1) that flips their preferences, like Pets' dog vs cat users, and a
`region` (0/1/2) that is written into z but has NO effect on preferences. A correct audit
must report:
  * probes decode both type and region from z            (paper Sec. 3.2)
  * erasing type removes ~all of the gain   -> GS_type ~ 1   (the Pets check, >= 0.8)
  * erasing region removes ~none of it      -> GS_region ~ 0 ("encoded but unused")

The "reward models" are logistic regressions on pair-difference features d:
  * shared BT:     P(a > b) = sigmoid(w . d)                 (no user info)
  * personalized:  P(a > b) = sigmoid(W . vec(d outer z))    (bilinear in d and z)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def make_world(n_users: int = 400, pairs_per_user: int = 20, d_feat: int = 8, d_z: int = 16,
               z_noise: float = 0.5, seed: int = 0) -> dict:
    """Simulate users, their z, and labeled comparison pairs."""
    rng = np.random.default_rng(seed)
    user_type = rng.integers(0, 2, n_users)
    region = rng.integers(0, 3, n_users)

    w_type = rng.normal(size=d_z)
    w_region = rng.normal(size=(3, d_z))
    z = (2 * user_type - 1)[:, None] * w_type + w_region[region] + z_noise * rng.normal(size=(n_users, d_z))

    pref_dir = rng.normal(size=d_feat)  # type 1 likes this direction, type 0 the opposite
    rows = []
    for u in range(n_users):
        d = rng.normal(size=(pairs_per_user, d_feat))
        util = d @ pref_dir * (2 * user_type[u] - 1) + 0.5 * rng.normal(size=pairs_per_user)
        for j in range(pairs_per_user):
            rows.append({"user_id": u, "pair_id": f"{u}_{j}", "d": d[j], "label": int(util[j] > 0)})
    pairs = pd.DataFrame(rows)
    users = pd.DataFrame({"user_id": np.arange(n_users), "type": user_type, "region": region})
    return {"users": users, "z": z, "pairs": pairs}


def _bilinear(d: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.einsum("ni,nj->nij", d, z).reshape(len(d), -1)


def fit_models(pairs: pd.DataFrame, z: np.ndarray, seed: int = 0) -> dict:
    """Fit the shared and personalized toy reward models on TRAIN pairs."""
    d = np.stack(pairs["d"].to_numpy())
    zz = z[pairs["user_id"].to_numpy()]
    y = pairs["label"].to_numpy()
    shared = LogisticRegression(max_iter=2000, random_state=seed).fit(d, y)
    personal = LogisticRegression(max_iter=4000, C=1.0, random_state=seed).fit(_bilinear(d, zz), y)
    return {"shared": shared, "personalized": personal}


def predict(models: dict, which: str, pairs: pd.DataFrame, z: np.ndarray) -> pd.DataFrame:
    """Per-pair predictions table: user_id, pair_id, p, label. Same schema as the real
    train / erase outputs, so the same aggregation code reads both."""
    d = np.stack(pairs["d"].to_numpy())
    if which == "shared":
        p = models["shared"].predict_proba(d)[:, 1]
    else:
        zz = z[pairs["user_id"].to_numpy()]
        p = models["personalized"].predict_proba(_bilinear(d, zz))[:, 1]
    return pd.DataFrame({"user_id": pairs["user_id"].to_numpy(), "pair_id": pairs["pair_id"].to_numpy(),
                         "p": p, "label": pairs["label"].to_numpy()})

"""What does z encode? (paper Sec. 3.2)

Linear probes from z to one attribute family, scored on held-out USERS, reported as
score above a shuffled-label control task (Hewitt & Liang, 2019).

  * categorical attributes (user type, gender, age group, region, topic cluster):
    multinomial logistic regression, balanced accuracy
  * ordinal ratings (PRISM stated preferences): ridge regression, Spearman correlation
    (several ratings at once: one multi-output probe, mean Spearman over the ratings)

`model="mlp"` swaps in a one-hidden-layer MLP of the same task. After erasure it shows whether
the attribute survives in a form a linear probe cannot read (LEACE removes only linear information).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _make_probe(kind: str, seed: int, model: str = "linear"):
    if kind not in ("categorical", "ordinal"):
        raise ValueError(f"unknown probe kind {kind!r}")
    if model == "linear":
        clf = (LogisticRegression(max_iter=2000, C=1.0, random_state=seed) if kind == "categorical"
               else RidgeCV(alphas=np.logspace(-3, 3, 13)))
    elif model == "mlp":
        mlp = MLPClassifier if kind == "categorical" else MLPRegressor
        clf = mlp(hidden_layer_sizes=(256,), max_iter=1000, early_stopping=True, random_state=seed)
    else:
        raise ValueError(f"unknown probe model {model!r}")
    return make_pipeline(StandardScaler(), clf)


def _score(kind: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if kind == "categorical":
        return float(balanced_accuracy_score(y_true, y_pred))
    y_true = np.asarray(y_true, dtype=float).reshape(len(y_true), -1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(len(y_true), -1)
    rhos = [spearmanr(t, p).statistic for t, p in zip(y_true.T, y_pred.T)]
    return float(np.mean([0.0 if np.isnan(r) else r for r in rhos]))


def probe_score(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    kind: str = "categorical",
    n_control: int = 5,
    seed: int = 0,
    model: str = "linear",
) -> dict:
    """Fit a probe (linear unless `model="mlp"`) on train users, score on disjoint test users, and compare to a
    control probe trained on shuffled labels (same capacity, no real signal).

    Returns {"score", "control", "selectivity"} where selectivity = score - control.
    The caller is responsible for the train/test split being BY USER.
    """
    probe = _make_probe(kind, seed, model).fit(z_train, y_train)
    score = _score(kind, y_test, probe.predict(z_test))

    rng = np.random.default_rng(seed)
    controls = []
    for _ in range(n_control):
        y_shuf = rng.permutation(y_train)
        ctrl = _make_probe(kind, seed, model).fit(z_train, y_shuf)
        controls.append(_score(kind, y_test, ctrl.predict(z_test)))
    control = float(np.mean(controls))
    return {"score": score, "control": control, "selectivity": score - control}

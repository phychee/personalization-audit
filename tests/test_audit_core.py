"""Unit tests for the audit's math. Fast (seconds); run with `make test`."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

from zaudit.config import compose, config_hash, load_config
from zaudit.erasure import HiddenStateEraser, erase, fit_eraser, gain_share
from zaudit.probes import probe_score
from zaudit.stats import accuracy_bootstrap


def test_gain_share_basic_and_undefined():
    assert gain_share(0.90, 0.60, 0.60) == pytest.approx(1.0)
    assert gain_share(0.90, 0.90, 0.60) == pytest.approx(0.0)
    assert math.isnan(gain_share(0.601, 0.600, 0.600))  # gain below 0.5 pt -> undefined
    assert math.isnan(gain_share(0.58, 0.55, 0.60))     # negative gain -> undefined, not a flipped sign


def test_leace_removes_linear_information():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 2000)
    x = rng.normal(size=(2000, 10)) + np.eye(10)[y] * 3
    before = probe_score(x[:1000], y[:1000], x[1000:], y[1000:], seed=0)["selectivity"]
    x_er = erase(fit_eraser(x[:1000], y[:1000]), x)
    after = probe_score(x_er[:1000], y[:1000], x_er[1000:], y[1000:], seed=0)["selectivity"]
    assert before > 0.5 and abs(after) < 0.05


def test_leace_erases_signal_in_low_variance_directions():
    # rank 74 in 512 dims, class signal in the least-variance latent: a float32 fit leaves
    # selectivity 0.10-0.17 here (as on UF-P2's VPL z); float64 removes it
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 8000)
    scale = np.logspace(0.5, -3, 74)
    latent = rng.normal(size=(8000, 74)) * scale
    latent[:, -1] += scale[-1] * 2 * y
    x = latent @ np.linalg.qr(rng.normal(size=(512, 512)))[0][:74]
    x_er = erase(fit_eraser(x[:4000], y[:4000]), x)
    after = probe_score(x_er[:4000], y[:4000], x_er[4000:], y[4000:], n_control=1)["selectivity"]
    assert x_er.dtype == np.float32 and abs(after) < 0.05


def test_probe_control_near_chance_on_noise():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(600, 20)), rng.integers(0, 2, 600)
    assert abs(probe_score(x[:300], y[:300], x[300:], y[300:])["selectivity"]) < 0.1


def test_user_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"user_id": np.repeat(np.arange(50), 10),
                       "p": rng.uniform(size=500), "label": rng.integers(0, 2, 500)})
    ci = accuracy_bootstrap({"m": df}, lambda a: a["m"], n_boot=200)
    assert ci["lo"] <= ci["estimate"] <= ci["hi"] and ci["n_users"] == 50


def test_load_config_applies_overrides_and_rejects_malformed_ones(tmp_path):
    path = tmp_path / "exp.yaml"
    path.write_text("seed: 0\nworld: {n_users: 400}\n")
    assert load_config(path, ["seed=1", "world.n_users=200", "train.lr=1e-5"]) == {
        "seed": 1, "world": {"n_users": 200}, "train": {"lr": 1e-5}}
    with pytest.raises(ValueError, match="key=value"):
        load_config(path, ["seed"])


def test_hidden_state_eraser_only_touches_masked_positions():
    torch.manual_seed(0)
    layers = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(2)])
    x = torch.randn(200, 4); y = (x[:, 0] > 0).long().numpy()
    hse = HiddenStateEraser(layers, {0: fit_eraser(x, y)})
    h = torch.randn(1, 5, 4)
    mask = torch.tensor([[True, True, False, False, False]])
    plain = layers[0](h)
    with hse.active(mask):
        hooked = layers[0](h)
    assert torch.allclose(hooked[0, 2:], plain[0, 2:])        # scored tokens untouched
    assert not torch.allclose(hooked[0, :2], plain[0, :2])    # history tokens erased
    assert torch.allclose(layers[0](h), plain)                # hooks removed afterwards


def test_compose_merges_dataset_and_method():
    cfg = compose("pets", "vpl", seed=3, overrides=["train.lr=1e-5"])
    assert cfg["dataset"]["name"] == "pets" and cfg["method"]["name"] == "vpl"
    assert cfg["seed"] == 3 and cfg["train"]["lr"] == pytest.approx(1e-5)
    assert config_hash(cfg) == config_hash({**cfg, "seed": 4})   # seed excluded from hash


def test_mlp_probe_reads_what_survives_linear_erasure():
    # the class shifts one coordinate (linear) and is the XOR of two others (not linear)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4000, 4))
    y = (x[:, 0] * x[:, 1] > 0).astype(int)
    x[:, 2] += 2 * y
    x_er = erase(fit_eraser(x[:2000], y[:2000]), x)
    linear = probe_score(x_er[:2000], y[:2000], x_er[2000:], y[2000:], n_control=2)
    mlp = probe_score(x_er[:2000], y[:2000], x_er[2000:], y[2000:], n_control=2, model="mlp")
    assert abs(linear["selectivity"]) < 0.1 and mlp["selectivity"] > 0.2


def test_mlp_probe_handles_ratings_and_unknown_models_raise():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(400, 3))
    y = np.round(x[:, 0] ** 2)  # not monotone in x, so only a nonlinear probe can rank it
    assert probe_score(x[:200], y[:200], x[200:], y[200:], kind="ordinal", model="mlp",
                       n_control=2)["selectivity"] > 0.3
    with pytest.raises(ValueError, match="probe model"):
        probe_score(x[:200], y[:200] > 0, x[200:], y[200:] > 0, model="forest")

"""Shared reward + per-user axes (zaudit.axes): the per-user fit, training on a tiny Qwen2, export."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2Model

from zaudit import axes, pipeline

ROOT = Path(__file__).resolve().parents[1]


def random_fit_inputs(seed=0, batch=3, m=4, k=2):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, m, generator=g), torch.randn(batch, m, k, generator=g), torch.ones(batch, m)


def objective_grad(a, d, mask, prior, w):
    p = torch.sigmoid(a + (d @ w.unsqueeze(-1)).squeeze(-1))
    return -((1 - p) * mask).unsqueeze(-1).mul(d).sum(1) + prior * w


# --- the per-user fit ---

def test_fit_reaches_the_regularized_optimum():
    a, d, mask = random_fit_inputs()
    w = axes.fit_user_weights(a, d, mask, prior=1.0, steps=8)
    assert objective_grad(a, d, mask, 1.0, w).abs().max() < 1e-5


def test_a_history_that_says_nothing_leaves_the_shared_model():
    a, d, mask = random_fit_inputs()
    w = axes.fit_user_weights(a, torch.zeros_like(d), mask, prior=1.0)
    assert torch.equal(w, torch.zeros_like(w))


def test_reversing_the_history_labels_reverses_the_weights():
    _, d, mask = random_fit_inputs()
    a = torch.zeros(d.shape[:2])  # the shared reward has no opinion on these pairs
    w = axes.fit_user_weights(a, d, mask, prior=1.0)
    assert torch.allclose(axes.fit_user_weights(a, -d, mask, prior=1.0), -w, atol=1e-6)


def test_a_stronger_prior_shrinks_users_toward_the_shared_model():
    a, d, mask = random_fit_inputs()
    loose, tight = (axes.fit_user_weights(a, d, mask, prior=p).norm(dim=1) for p in (0.1, 10.0))
    assert (tight < loose).all()


def test_padded_history_pairs_are_ignored():
    a, d, mask = random_fit_inputs(m=3)
    w = axes.fit_user_weights(a, d, mask, prior=1.0)
    pad = lambda x: torch.cat([x, 5 * torch.ones_like(x[:, :1])], 1)
    padded_mask = torch.cat([mask, torch.zeros_like(mask[:, :1])], 1)
    assert torch.allclose(axes.fit_user_weights(pad(a), pad(d), padded_mask, prior=1.0), w, atol=1e-6)


def test_training_can_backpropagate_through_the_fit():
    a, d, mask = random_fit_inputs()
    d.requires_grad_(True)
    axes.fit_user_weights(a, d, mask, prior=1.0).sum().backward()
    assert d.grad.abs().sum() > 0


# --- training on two opposite user types, tiny random Qwen2 ---

@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


def tiny_model(tokenizer, k=2):
    cfg = Qwen2Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, pad_token_id=tokenizer.pad_token_id)
    torch.manual_seed(0)
    return axes.AxesRewardModel(Qwen2Model(cfg), k)


CATS = ["Cats purr.", "Cats nap.", "Cats climb.", "Cats hunt."]
DOGS = ["Dogs bark.", "Dogs fetch.", "Dogs swim.", "Dogs guard."]


def examples(n, seed):
    """Cat people always choose the cat sentence, dog people the dog one. History and target
    use different sentences, so only what transfers from the history can predict the target.
    Rows come in (cat, dog) twins on the same pairs, so one shared ranking gets exactly half."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        cat = i % 2 == 0
        if cat:
            h, t = rng.choice(2, 2, replace=False), 2 + rng.integers(2)
        past = [{"prompt": "Pets?", "chosen": (CATS if cat else DOGS)[j], "rejected": (DOGS if cat else CATS)[j]}
                for j in h]
        rows.append({"pair_id": f"p{i}", "user_type": "cat" if cat else "dog", "past": past, "prompt": "Pets?",
                     "chosen": (CATS if cat else DOGS)[t], "rejected": (DOGS if cat else CATS)[t]})
    return pd.DataFrame(rows)


METHOD = {"k": 2, "prior": 0.1, "newton_steps": 5, "shared_loss_weight": 0.5, "micro_batch": 4,
          "head_lr": 3e-2}
PARAMS = {"lr": 3e-2, "epochs": 15, "batch_size": 8, "max_norm": 1.0, "warmup_ratio": 0.0}


@pytest.fixture(scope="module")
def trained(tokenizer):
    model = tiny_model(tokenizer)
    train = examples(32, seed=0)
    items = [axes.row_items(tokenizer, r) for r in train.itertuples()]
    axes.fit(model, items, tokenizer.pad_token_id, PARAMS, METHOD, seed=0)
    return model


def test_personalizes_where_a_shared_reward_cannot(trained, tokenizer):
    out = axes.export_rows(trained, tokenizer, examples(16, seed=1), METHOD["prior"], METHOD["newton_steps"])
    personal = (out["reward_chosen"][:, 0] > out["reward_rejected"][:, 0]).mean()
    shared = (out["shared_chosen"] > out["shared_rejected"]).mean()
    assert personal == 1.0
    assert shared <= 0.5  # twins: same pairs, opposite labels


def test_swapping_in_the_other_types_weights_flips_the_prediction(trained, tokenizer):
    df = examples(16, seed=1)
    out = axes.export_rows(trained, tokenizer, df, METHOD["prior"], METHOD["newton_steps"])
    other = np.roll(out["z"], 1, axis=0)  # neighbours have the other type
    flip = lambda side: out[f"shared_{side}"] + (out[f"axes_{side}"] * other).sum(1)
    assert (flip("chosen") < flip("rejected")).all()


def test_saved_model_scores_the_same(trained, tokenizer, tmp_path):
    trained.save(tmp_path, tokenizer)
    loaded, tok = axes.AxesRewardModel.load(tmp_path, device="cpu")
    df = examples(4, seed=2)
    before, after = (axes.export_rows(m, tok, df, 0.1, 5) for m in (trained, loaded))
    assert np.allclose(before["reward_chosen"], after["reward_chosen"], atol=1e-5)
    assert np.allclose(before["z"], after["z"], atol=1e-5)


# --- resample scores a swap with the donor's weights ---

def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resample_uses_the_donors_weights(tmp_path):
    test = pd.DataFrame({"pair_id": ["p0", "p1"], "user_id": ["u0", "u1"]})
    np.savez(tmp_path / "test.npz", pair_id=np.array(["p0", "p1"]), z=np.array([[1.0, 0.0], [0.0, 2.0]]),
             shared_chosen=np.array([0.5, 0.0]), shared_rejected=np.array([0.0, 0.0]),
             axes_chosen=np.array([[1.0, 1.0], [3.0, 1.0]]), axes_rejected=np.zeros((2, 2)))
    rows = pd.DataFrame({"pair_id": ["p0", "p0"], "donor_id": ["u0", "u1"]})
    chosen, rejected = load_script("resample").score(tmp_path, "axes", test, rows, {})
    assert np.allclose(chosen, [0.5 + 1.0, 0.5 + 2.0]) and np.allclose(rejected, [0.0, 0.0])


def test_heads_learn_at_their_own_rate(tokenizer):
    model = tiny_model(tokenizer)
    before = model.decoder.embed_tokens.weight.detach().clone(), model.axes.weight.detach().clone()
    items = [axes.row_items(tokenizer, r) for r in examples(8, seed=0).itertuples()]
    params = {**PARAMS, "lr": 0.0, "epochs": 1}
    axes.fit(model, items, tokenizer.pad_token_id, params, METHOD, seed=0)
    assert torch.equal(model.decoder.embed_tokens.weight, before[0])  # backbone lr 0: unchanged
    assert not torch.equal(model.axes.weight, before[1])


def test_export_saves_and_loads_back(trained, tokenizer, tmp_path):
    df = examples(4, seed=2)
    np.savez(tmp_path / "test.npz", **axes.export_rows(trained, tokenizer, df, 0.1, 5))
    out = pipeline.load_vpl_export(tmp_path, "test", df.pair_id.tolist()[::-1])
    assert list(out["pair_id"]) == df.pair_id.tolist()[::-1]

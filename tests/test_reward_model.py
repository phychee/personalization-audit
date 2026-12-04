"""Our tokenization and scoring against PLUS's own code, on a tiny random Qwen2."""
import ast
import importlib.util
import sys
import types
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import torch
from torch import nn
from transformers import AutoConfig, AutoTokenizer, Qwen2Config, Qwen2Model, Qwen2PreTrainedModel

from zaudit.data import user_message
from zaudit.erasure import HiddenStateEraser, erasure_sites, fit_hidden_state_erasers
from zaudit.reward_model import MAX_LEN, RewardModel, collate, encode, messages, span_prefix

UPSTREAM = Path(__file__).resolve().parents[1] / "third_party/plus/openrlhf"

HISTORY = "Here is a request.\nThe user chose `Cats purr.` The user rejected `Dogs bark."
CASES = [
    ("shared_bt", "Talk about pets.", "Cats purr."),
    ("icl", "Talk about pets.", "Dogs fetch sticks.\n"),
    ("plus_untrained", "Multi\n\nline prompt with `code`", "A longer answer.\n\n- one\n- two"),
] * 7  # 21 rows


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


@pytest.fixture(scope="module")
def upstream_dataset():
    """openrlhf/datasets/reward_dataset.py, without importing the rest of OpenRLHF (needs deepspeed)."""
    package = types.ModuleType("plus_datasets")
    package.__path__ = [str(UPSTREAM / "datasets")]
    sys.modules["plus_datasets"] = package
    spec = importlib.util.spec_from_file_location(
        "plus_datasets.reward_dataset", UPSTREAM / "datasets/reward_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def upstream_model(tokenizer):
    """The class built by upstream `_get_reward_model`, extracted from its source."""
    tree = ast.parse((UPSTREAM / "models/model.py").read_text(encoding="utf-8"))
    func = next(n for n in tree.body if getattr(n, "name", "") == "_get_reward_model")
    scope = {"torch": torch, "nn": nn, "Optional": Optional, "AutoConfig": AutoConfig}
    exec(compile(ast.Module([func], []), "model.py", "exec"), scope)  # noqa: S102 (our vendored code)
    cls = scope["_get_reward_model"](Qwen2PreTrainedModel, Qwen2Model)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, pad_token_id=tokenizer.pad_token_id)
    cfg.normalize_reward = False
    torch.manual_seed(0)
    return cls(cfg).eval()


@pytest.fixture(scope="module")
def ours(upstream_model, tokenizer, tmp_path_factory):
    path = tmp_path_factory.mktemp("ckpt")
    upstream_model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return RewardModel.load(path, device="cpu")


def encoded(tokenizer, method, prompt, response):
    text, span = user_message(method, prompt, history=HISTORY, summary="Likes cats.")
    return encode(tokenizer, text, response, span)


def test_tokens_equal_upstream(tokenizer, upstream_dataset):
    for method, prompt, response in CASES[:3]:
        text, span = user_message(method, prompt, history=HISTORY, summary="Likes cats.")
        chat = messages(text, response)
        p, chosen, rejected, margin = upstream_dataset.preprocess_data(
            {"chosen": chat, "rejected": chat}, apply_chat_template=tokenizer.apply_chat_template
        )
        dataset = object.__new__(upstream_dataset.RewardDataset)
        dataset.tokenizer, dataset.max_length = tokenizer, MAX_LEN
        dataset.prompts, dataset.chosens, dataset.rejects, dataset.extras = [p], [chosen], [rejected], [margin]
        assert encode(tokenizer, text, response, span)[0] == dataset[0][0][0].tolist()


def test_rewards_equal_upstream(tokenizer, upstream_model, ours):
    items = [encoded(tokenizer, *case) for case in CASES]
    theirs = []
    for ids, _ in items:
        with torch.no_grad():
            theirs.append(float(upstream_model(torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.long))[0]))
    np.testing.assert_allclose(ours.rewards(items, batch_size=5), theirs, atol=1e-5)


@pytest.mark.parametrize("method, z", [("icl", HISTORY), ("plus_untrained", "Likes cats.")])
def test_mask_decodes_to_z_and_is_the_same_for_both_responses(tokenizer, method, z):
    chosen = encoded(tokenizer, method, "Prompt", "Cats purr.")
    rejected = encoded(tokenizer, method, "Prompt", "Dogs bark loudly.")
    assert span_prefix(*chosen) == span_prefix(*rejected)
    covered = tokenizer.decode([t for t, m in zip(*chosen) if m])
    assert z in covered and "In the following" not in covered and "im_start" not in covered


def test_user_blind_has_no_mask(tokenizer):
    assert not any(encoded(tokenizer, "shared_bt", "Prompt", "Response")[1])


def test_mean_states_ignore_what_follows_z(tokenizer, ours):
    full = [encoded(tokenizer, "icl", "Prompt", r) for r in ("Cats purr.", "Something else entirely.")]
    z = ours.mean_states(full + [span_prefix(*full[0])])
    np.testing.assert_allclose(z[0], z[1], atol=1e-5)
    np.testing.assert_allclose(z[0], z[2], atol=1e-5)


def test_erasure_changes_the_reward_only_when_there_is_a_z(tokenizer, ours):
    a = encoded(tokenizer, "plus_untrained", "Prompt", "Cats.")
    text, span = user_message("plus_untrained", "Prompt", summary="Prefers dogs a lot.")
    b = encode(tokenizer, text, "Cats.", span)
    inputs, positions = collate([a, b], tokenizer.pad_token_id, "cpu")
    erasers = fit_hidden_state_erasers(ours.decoder, [(inputs, positions, [0, 1])], n_classes=2)
    blind = encoded(tokenizer, "shared_bt", "Prompt", "Cats.")
    plain, erased = ours.rewards([a, blind]), ours.rewards([a, blind], erasers=erasers)
    assert plain[0] != pytest.approx(erased[0], abs=1e-7)
    assert plain[1] == pytest.approx(erased[1], abs=1e-6)


def test_mean_states_read_z_with_the_erasers_on(tokenizer, ours):
    a = encoded(tokenizer, "plus_untrained", "Prompt", "Cats.")
    text, span = user_message("plus_untrained", "Prompt", summary="Prefers dogs a lot.")
    b = encode(tokenizer, text, "Cats.", span)
    items = [span_prefix(*a), span_prefix(*b)]
    inputs, positions = collate(items, tokenizer.pad_token_id, "cpu")
    erasers = fit_hidden_state_erasers(ours.decoder, [(inputs, positions, [0, 1])], n_classes=2)
    hse = HiddenStateEraser(erasure_sites(ours.decoder), erasers)
    with torch.no_grad(), hse.active(positions, inputs["input_ids"]):
        hidden = ours.decoder(**inputs).last_hidden_state
    expected = np.stack([hidden[i][positions[i]].mean(0).numpy() for i in range(2)])
    np.testing.assert_allclose(ours.mean_states(items, erasers=erasers), expected, atol=1e-5)
    assert not np.allclose(ours.mean_states(items), expected, atol=1e-5)


def test_too_long_raises_instead_of_truncating(tokenizer):
    with pytest.raises(ValueError, match="exceeds"):
        encode(tokenizer, "word " * (MAX_LEN + 1), "response")


def test_empty_z_raises(tokenizer):
    with pytest.raises(ValueError, match="no tokens"):
        encode(tokenizer, "text", "response", (2, 2))


def test_checkpoint_without_head_raises(tokenizer, ours, tmp_path):
    ours.decoder.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="no score.weight"):
        RewardModel.load(tmp_path, device="cpu")

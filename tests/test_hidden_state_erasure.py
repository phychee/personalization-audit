"""HiddenStateEraser on a tiny random Qwen2: no leak, no collateral edits, right device."""
import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2Model

from zaudit.erasure import (
    GroupedEraser,
    GroupedFitter,
    HiddenStateEraser,
    erasure_sites,
    fit_eraser,
    fit_hidden_state_erasers,
    move_eraser,
    token_groups,
)

N_SPAN = 3  # tokens 0..2 are the history, 3..5 are being scored


@pytest.fixture
def model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32)
    return Qwen2Model(cfg).eval()


@pytest.fixture
def batches():
    """Two batches of users whose first history token depends on their type."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(2):
        y = rng.integers(0, 2, 64)
        ids = rng.integers(4, 32, (64, 6))
        ids[:, 0] = y
        mask = np.zeros((64, 6), dtype=bool)
        mask[:, :N_SPAN] = True
        inputs = {"input_ids": torch.tensor(ids), "attention_mask": torch.ones(64, 6, dtype=torch.long)}
        out.append((inputs, torch.tensor(mask), y))
    return out


def states_at(model, site, inputs):
    seen = []

    def grab(module, args, output):
        seen.append((output[0] if isinstance(output, tuple) else output).detach())

    handle = site.register_forward_hook(grab)
    with torch.no_grad():
        model(**inputs)
    handle.remove()
    return seen[0]


def test_sites_start_at_the_embedding(model):
    sites = erasure_sites(model)
    assert sites[0] is model.embed_tokens and sites[1:] == list(model.layers)


def test_scored_tokens_cannot_read_unerased_history_in_the_first_layer(model, batches):
    sites = erasure_sites(model)
    erasers = fit_hidden_state_erasers(model, batches, n_classes=2)
    inputs, mask, _ = batches[0]
    plain = states_at(model, sites[1], inputs)
    with HiddenStateEraser(sites, erasers).active(mask, inputs["input_ids"]):
        erased = states_at(model, sites[1], inputs)
    assert not torch.allclose(erased[:, N_SPAN:], plain[:, N_SPAN:])


def test_scored_tokens_own_embeddings_are_untouched(model, batches):
    sites = erasure_sites(model)
    erasers = fit_hidden_state_erasers(model, batches, n_classes=2)
    inputs, mask, _ = batches[0]
    plain = states_at(model, sites[0], inputs)
    with HiddenStateEraser(sites, erasers).active(mask, inputs["input_ids"]):
        erased = states_at(model, sites[0], inputs)
    assert torch.equal(erased[:, N_SPAN:], plain[:, N_SPAN:])


def test_every_site_loses_the_class_mean_difference(model, batches):
    """LEACE's guarantee holds at each site only if it was fit with earlier sites already erased."""
    sites = erasure_sites(model)
    erasers = fit_hidden_state_erasers(model, batches, n_classes=2)
    for i, site in enumerate(sites):
        before, after, labels = [], [], []
        for inputs, mask, y in batches:
            with HiddenStateEraser(sites, {j: erasers[j] for j in range(i)}).active(mask, inputs["input_ids"]):
                before.append(states_at(model, site, inputs)[mask])
            with HiddenStateEraser(sites, erasers).active(mask, inputs["input_ids"]):
                # registered after the eraser's hook, so this sees the erased states
                after.append(states_at(model, site, inputs)[mask])
            labels += np.repeat(y, N_SPAN).tolist()
        label = torch.tensor(labels) == 1

        def gap(x, label=label):
            x = torch.cat(x)
            return float((x[label].mean(0) - x[~label].mean(0)).norm())

        assert gap(after) < 0.05 * gap(before), f"site {i}"


def test_move_eraser_moves_every_tensor():
    x = torch.randn(100, 4)
    moved = move_eraser(fit_eraser(x, (x[:, 0] > 0).numpy()), "meta", torch.float32)
    for t in (moved.proj_left, moved.proj_right, moved.bias):
        assert t.device.type == "meta" and t.dtype == torch.float32


def class_gap(x, label):
    return float((x[label].mean(0) - x[~label].mean(0)).norm())


def test_grouped_eraser_removes_a_difference_that_cancels_when_pooled():
    """Type flips a direction's sign between two tokens: pooled means match, per-token ones do not.
    One pooled eraser leaves it; one eraser per token removes it."""
    torch.manual_seed(0)
    n, v = 4000, torch.tensor([3.0, 0, 0, 0])
    tokens = torch.arange(n) % 2
    y = torch.randint(0, 2, (n,))
    x = torch.randn(n, 4) + torch.where(tokens == y, 1.0, -1.0)[:, None] * v
    fitter = GroupedFitter(torch.tensor([0, 1]), 4, 2, "cpu")
    fitter.update(x, tokens, y)
    grouped = fitter.eraser()(x, tokens)
    pooled = fit_eraser(x, y.numpy())(x)
    for t in (0, 1):
        sel, label = tokens == t, y[tokens == t] == 1
        assert class_gap(grouped[sel], label) < 0.05 * class_gap(x[sel], label)
        assert class_gap(pooled[sel], label) > 0.5 * class_gap(x[sel], label)


def test_token_groups_keep_frequent_history_tokens_and_pool_the_rest():
    ids = torch.tensor([[5, 5, 5, 6, 6, 7, 9, 9, 9, 9]])
    mask = torch.tensor([[True] * 9 + [False]])  # the last 9 is not history
    group_of = token_groups([({"input_ids": ids}, mask, [0])], vocab_size=10, min_tokens=2, max_groups=1)
    assert group_of[5] == 0  # most frequent history token
    assert group_of[[6, 7, 9, 0]].eq(1).all()  # beyond max_groups, rare, or not history: shared


def test_grouped_eraser_keeps_groups_it_never_saw():
    x = torch.randn(4, 3)
    eraser = GroupedEraser(torch.tensor([0, 1]), {0: fit_eraser(torch.randn(50, 3), np.arange(50) % 2)})
    out = eraser(x, torch.tensor([1, 1, 0, 1]))
    assert torch.equal(out[[0, 1, 3]], x[[0, 1, 3]]) and not torch.equal(out[2], x[2])


def test_every_site_loses_the_class_mean_difference_within_each_token_group(model, batches):
    sites = erasure_sites(model)
    erasers = fit_hidden_state_erasers(model, batches, n_classes=2, min_tokens=10)
    group_of = erasers[0].group_of
    assert len(erasers[0].erasers) > 2  # several token groups, not just the shared one
    for i, site in enumerate(sites):
        before, after, groups, labels = [], [], [], []
        for inputs, mask, y in batches:
            with HiddenStateEraser(sites, {j: erasers[j] for j in range(i)}).active(mask, inputs["input_ids"]):
                before.append(states_at(model, site, inputs)[mask])
            with HiddenStateEraser(sites, erasers).active(mask, inputs["input_ids"]):
                after.append(states_at(model, site, inputs)[mask])
            groups.append(group_of[inputs["input_ids"][mask]])
            labels += np.repeat(y, N_SPAN).tolist()
        before, after, groups = torch.cat(before), torch.cat(after), torch.cat(groups)
        label = torch.tensor(labels) == 1
        for g in groups.unique():
            sel = groups == g
            if label[sel].all() or not label[sel].any():
                continue  # a token only one class uses: nothing within the group to equalize
            assert class_gap(after[sel], label[sel]) < 0.05 * class_gap(before[sel], label[sel]) + 1e-4, \
                f"site {i}, group {int(g)}"

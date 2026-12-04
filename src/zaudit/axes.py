"""Shared reward plus per-user axes: a low-rank factor model of the personalized reward.

Design from the audit: on UF-P2, ICL and VPL encode the user type
but the reward model ignores it; MRM and P-TTT, which put the user into the reward itself,
gain. This method keeps one shared reward and adds a small per-user term:

    r(x, y | user) = s(x, y) + w_u . phi(x, y)

  s       shared Bradley-Terry reward: quality everyone agrees on. Trained also on its own, so
          it is the shared model the method falls back to.
  phi     K shared "preference axes" (e.g. how honest, how helpful), on the same backbone.
  w_u     K numbers per user, fit to the user's labeled history by L2-regularized logistic
          regression with s held as an offset. The prior pulls w_u to 0, so a history that
          says little leaves the shared model; reversing the history's labels moves w_u the
          other way (not exactly to -w_u, since the shared margin stays in the fit).

The user enters only as w_u: no network weight changes per user. The reward is linear in w_u,
so a different w_u changes the margin wherever phi separates the two responses, but training
can still learn axes that barely separate them, and the prior can shrink w_u: use is made
possible and measurable, not forced. Training fits w_u on the history and scores only the
user's target pair (MAML-style), and the user reaches the model only
through K numbers, so the only thing that lowers the loss is information that transfers from
a user's history to their new pairs. w_u is z for the audit (extract_z, probe, resample).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from zaudit.reward_model import collate, encode


def fit_user_weights(a: torch.Tensor, d: torch.Tensor, mask: torch.Tensor, prior: float,
                     steps: int = 5) -> torch.Tensor:
    """w per user: argmin of sum_i mask_i * softplus(-(a_i + d_i . w)) + prior/2 * |w|^2.

    a: (B, m) shared-reward margin (chosen - rejected) of each history pair; d: (B, m, K) axis
    margins; mask: (B, m), 1 for real pairs. Newton's method from w = 0; the problem is
    strictly convex for prior > 0, and the steps are differentiable, so training can
    backpropagate through the fit.
    """
    batch, _, k = d.shape
    w = d.new_zeros(batch, k)
    eye = torch.eye(k, dtype=d.dtype, device=d.device)
    for _ in range(steps):
        p = torch.sigmoid(a + (d @ w.unsqueeze(-1)).squeeze(-1))      # P(chosen) under w
        grad = -((1 - p) * mask).unsqueeze(-1).mul(d).sum(1) + prior * w
        curv = (p * (1 - p) * mask).unsqueeze(-1).unsqueeze(-1)
        hess = (curv * d.unsqueeze(-1) * d.unsqueeze(-2)).sum(1) + prior * eye
        w = w - torch.linalg.solve(hess, grad.unsqueeze(-1)).squeeze(-1)
    return w


class AxesRewardModel(nn.Module):
    """A decoder with two heads on the last token: the shared reward s and K axes phi."""

    def __init__(self, decoder, k: int):
        super().__init__()
        self.decoder = decoder
        width = decoder.config.hidden_size
        self.shared = nn.Linear(width, 1, bias=False)
        # not zero: with phi = 0 the fit gives w = 0, and w . phi then has no gradient
        self.axes = nn.Linear(width, k, bias=False)

    @classmethod
    def from_pretrained(cls, name: str, k: int, dtype=torch.float32) -> AxesRewardModel:
        """A new model on the pretrained backbone `name`, with K freshly initialized axes."""
        return cls(AutoModel.from_pretrained(name, dtype=dtype), k)

    def features(self, items: list[tuple[list[int], list[bool]]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(s, phi) of each tokenized (prompt, response): shapes (n,) and (n, K)."""
        device = next(self.parameters()).device
        inputs, _ = collate(items, pad_id, device)
        # bf16 only while training on GPU; scoring stays float32 (bf16 rounds many margins to ties)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.training and device.type == "cuda"):
            hidden = self.decoder(**inputs).last_hidden_state
        last = hidden[torch.arange(len(items), device=device), inputs["attention_mask"].sum(1) - 1]
        last = last.to(self.shared.weight.dtype)
        return self.shared(last)[:, 0], self.axes(last)

    def save(self, path: Path, tokenizer) -> None:
        """Save the backbone, tokenizer and the shared and axis heads to `path`."""
        self.decoder.save_pretrained(path)
        tokenizer.save_pretrained(path)
        torch.save({"shared": self.shared.state_dict(), "axes": self.axes.state_dict()}, path / "heads.pt")

    @classmethod
    def load(cls, path: Path, device: str = "cuda") -> tuple[AxesRewardModel, object]:
        """Load a model saved by `save`, in eval mode on `device`, with its tokenizer."""
        heads = torch.load(path / "heads.pt", map_location="cpu", weights_only=True)
        model = cls(AutoModel.from_pretrained(path, dtype=torch.float32), heads["axes"]["weight"].shape[0])
        model.shared.load_state_dict(heads["shared"])
        model.axes.load_state_dict(heads["axes"])
        return model.to(device).eval(), AutoTokenizer.from_pretrained(path)


def row_items(tokenizer, row) -> list[tuple[list[int], list[bool]]]:
    """Tokenized sequences of one example: each history pair (chosen, rejected), then the
    target's chosen and rejected. No history in any prompt: the user enters only through w."""
    pairs = [(p["prompt"], p["chosen"], p["rejected"]) for p in row.past]
    pairs.append((row.prompt, row.chosen, row.rejected))
    return [encode(tokenizer, prompt, response) for prompt, c, r in pairs for response in (c, r)]


def forward_rows(model: AxesRewardModel, rows: list[list], pad_id: int, prior: float,
                 steps: int) -> dict[str, torch.Tensor]:
    """Fit w on each row's history and score its target. rows: row_items of each example."""
    flat = [item for items in rows for item in items]
    s, phi = (x.float() for x in model.features(flat, pad_id))  # the fit solves in float32
    n_hist = max(len(items) // 2 - 1 for items in rows)
    k = phi.shape[1]
    a = s.new_zeros(len(rows), n_hist)
    d = s.new_zeros(len(rows), n_hist, k)
    mask = s.new_zeros(len(rows), n_hist)
    target = []
    start = 0
    for i, items in enumerate(rows):
        n = len(items) // 2 - 1
        idx = torch.arange(start, start + 2 * n, 2, device=s.device)
        a[i, :n], d[i, :n], mask[i, :n] = s[idx] - s[idx + 1], phi[idx] - phi[idx + 1], 1
        target.append(start + 2 * n)
        start += len(items)
    w = fit_user_weights(a, d, mask, prior, steps)
    t = torch.tensor(target, device=s.device)
    return {"w": w, "shared_chosen": s[t], "shared_rejected": s[t + 1],
            "axes_chosen": phi[t], "axes_rejected": phi[t + 1]}


def rewards(out: dict[str, torch.Tensor], w: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Personalized rewards of the target's chosen and rejected responses. w defaults to the
    user's own; the resample ablation passes a donor's."""
    w = out["w"] if w is None else w
    return (out["shared_chosen"] + (out["axes_chosen"] * w).sum(-1),
            out["shared_rejected"] + (out["axes_rejected"] * w).sum(-1))


def loss(out: dict[str, torch.Tensor], shared_weight: float) -> torch.Tensor:
    """BT loss of the personalized target margin, plus the shared reward's own BT loss so that
    s stays the shared model the method falls back to when w = 0."""
    chosen, rejected = rewards(out)
    personal = F.softplus(-(chosen - rejected)).mean()
    shared = F.softplus(-(out["shared_chosen"] - out["shared_rejected"])).mean()
    return personal + shared_weight * shared


def fit(model: AxesRewardModel, items: list[list], pad_id: int, params: dict, method: dict, seed: int,
        log=None) -> None:
    """Train on row_items of each training example: AdamW, cosine schedule with warmup,
    gradient clipping, `batch_size` examples per step in micro-batches of `method["micro_batch"]`.
    The backbone uses `params["lr"]`; the new heads use `method["head_lr"]`."""
    heads = [*model.shared.parameters(), *model.axes.parameters()]
    opt = torch.optim.AdamW([{"params": model.decoder.parameters(), "lr": params["lr"]},
                             {"params": heads, "lr": method["head_lr"]}])
    total = math.ceil(len(items) / params["batch_size"]) * params["epochs"]
    sched = get_cosine_schedule_with_warmup(opt, int(params["warmup_ratio"] * total), total)
    rng = np.random.default_rng(seed)
    model.train()
    step = 0
    for _ in range(params["epochs"]):
        order = rng.permutation(len(items))
        for start in range(0, len(order), params["batch_size"]):
            batch = order[start : start + params["batch_size"]]
            value = 0.0
            for m in range(0, len(batch), method["micro_batch"]):
                micro = batch[m : m + method["micro_batch"]]
                out = forward_rows(model, [items[i] for i in micro], pad_id, method["prior"], method["newton_steps"])
                part = loss(out, method["shared_loss_weight"]) * len(micro) / len(batch)
                part.backward()
                value += part.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params["max_norm"])
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if log is not None:
                log({"train/loss": value, "train/lr": sched.get_last_lr()[0]}, step)
    model.eval()


@torch.no_grad()
def export_rows(model: AxesRewardModel, tokenizer, df, prior: float, steps: int,
                batch_size: int = 4) -> dict[str, np.ndarray]:
    """Per example: pair_id, the user's w as z, the target's s and phi, and the rewards, in
    the layout of VPL's export (pipeline.load_vpl_export reads both)."""
    parts = []
    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start : start + batch_size]
        out = forward_rows(model, [row_items(tokenizer, r) for r in chunk.itertuples()],
                           tokenizer.pad_token_id, prior, steps)
        chosen, rejected = rewards(out)
        parts.append({**{k: v.cpu().numpy() for k, v in out.items()},
                      "reward_chosen": chosen[:, None].cpu().numpy(),
                      "reward_rejected": rejected[:, None].cpu().numpy()})
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    data["z"] = data.pop("w")
    data["pair_id"] = df.pair_id.to_numpy(dtype=str)  # not object: np.load refuses pickled arrays
    return data

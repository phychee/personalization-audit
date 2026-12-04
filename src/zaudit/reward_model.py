"""Read, tokenize for, and score with the reward models that PLUS's `train_rm` saves.

We score with this instead of upstream `eval_rm`, which on a single JSON file evaluates
only its first 3% of rows and does not write per-pair predictions. Tests check that tokens
and rewards equal those of the upstream code.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer

from zaudit.erasure import HiddenStateEraser, erasure_sites

MAX_LEN = 16384  # upstream's default of 512 would cut off the response being scored


def messages(user_text: str, response: str) -> list[dict]:
    """One conversation, as `train_rm --apply_chat_template` expects it."""
    return [{"role": "user", "content": user_text}, {"role": "assistant", "content": response}]


def encode(tokenizer, user_text: str, response: str,
           span: tuple[int, int] | None = None) -> tuple[list[int], list[bool]]:
    """Token ids exactly as upstream's RewardDataset makes them, plus the mask of z's tokens."""
    text = tokenizer.apply_chat_template(messages(user_text, response), tokenize=False).rstrip("\n")
    if not text.endswith(tokenizer.eos_token):
        text += " " + tokenizer.eos_token
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > MAX_LEN:
        raise ValueError(f"{len(ids)} tokens exceeds {MAX_LEN}; the response would be truncated")

    mask = [False] * len(ids)
    if span is not None:
        if span[1] <= span[0]:
            raise ValueError("z covers no tokens")
        offset = text.index(user_text)
        start, end = offset + span[0], offset + span[1]
        # tokens straddling the boundary also carry z, so they are included
        mask = [s < end and e > start for s, e in enc["offset_mapping"]]
    return ids, mask


def span_prefix(ids: list[int], mask: list[bool]) -> tuple[list[int], list[bool]]:
    """Cut after z's last token. Its states cannot depend on anything later."""
    end = len(mask) - mask[::-1].index(True)
    return ids[:end], mask[:end]


def collate(items: list[tuple[list[int], list[bool]]], pad_id: int, device) -> tuple[dict, torch.Tensor]:
    """Right-pad (ids, mask) items into decoder kwargs and a position mask."""
    width = max(len(ids) for ids, _ in items)
    input_ids = torch.full((len(items), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(items), width), dtype=torch.long)
    positions = torch.zeros((len(items), width), dtype=torch.bool)
    for i, (ids, mask) in enumerate(items):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        attention[i, : len(ids)] = 1
        positions[i, : len(ids)] = torch.tensor(mask)
    inputs = {"input_ids": input_ids.to(device), "attention_mask": attention.to(device), "use_cache": False}
    return inputs, positions.to(device)


class RewardModel:
    """A saved `train_rm` checkpoint: a Qwen2 decoder and a linear `score` on the last token."""

    def __init__(self, decoder, score: torch.Tensor, tokenizer):
        self.decoder, self.weight, self.tokenizer = decoder.eval(), score, tokenizer
        self.device = next(decoder.parameters()).device

    @classmethod
    def load(cls, path: str | Path, device: str = "cuda") -> RewardModel:
        """Load a train_rm checkpoint: the decoder plus the `score` head read from its safetensors."""
        path = Path(path)
        # float32: in bf16 many chosen/rejected rewards round to exact ties
        decoder = AutoModel.from_pretrained(path, dtype=torch.float32).to(device)
        for file in sorted(path.glob("*.safetensors")):
            with safe_open(file, framework="pt") as f:
                if "score.weight" in f.keys():  # noqa: SIM118 (safe_open is not iterable)
                    weight = f.get_tensor("score.weight").float().to(device)
                    return cls(decoder, weight, AutoTokenizer.from_pretrained(path))
        raise ValueError(f"no score.weight in {path}")

    @torch.no_grad()
    def rewards(self, items: list[tuple[list[int], list[bool]]], erasers: dict | None = None,
                batch_size: int = 8) -> np.ndarray:
        """Reward of each item. With erasers, z's tokens are erased at every site."""
        out = np.empty(len(items))
        order = np.argsort([len(ids) for ids, _ in items])  # similar lengths together
        hse = HiddenStateEraser(erasure_sites(self.decoder), erasers) if erasers else None
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            inputs, positions = collate([items[i] for i in idx], self.tokenizer.pad_token_id, self.device)
            with hse.active(positions, inputs["input_ids"]) if hse else nullcontext():
                hidden = self.decoder(**inputs).last_hidden_state
            last = inputs["attention_mask"].sum(1) - 1
            out[idx] = (hidden[torch.arange(len(idx)), last] @ self.weight.T)[:, 0].cpu().numpy()
        return out

    @torch.no_grad()
    def mean_states(self, items: list[tuple[list[int], list[bool]]], erasers: dict | None = None,
                    batch_size: int = 8) -> np.ndarray:
        """Last-layer states averaged over z's tokens: how ICL's and PLUS's z is read (paper Sec. 2, Table 1).
        With erasers, z's tokens are erased at every site first, as in `rewards`."""
        out = [None] * len(items)
        order = np.argsort([len(ids) for ids, _ in items])
        hse = HiddenStateEraser(erasure_sites(self.decoder), erasers) if erasers else None
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            inputs, positions = collate([items[i] for i in idx], self.tokenizer.pad_token_id, self.device)
            with hse.active(positions, inputs["input_ids"]) if hse else nullcontext():
                hidden = self.decoder(**inputs).last_hidden_state
            for j, i in enumerate(idx):
                out[i] = hidden[j][positions[j]].float().mean(0).cpu().numpy()
        return np.stack(out)

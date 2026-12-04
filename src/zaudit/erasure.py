"""Secondary use test: LEACE erasure. The main use test (paper Sec. 3.3) is the resample ablation
(zaudit.resample); erasure passes the Pets check only for VPL's single-vector z
(docs/DECISIONS.md, Methods), so it is kept as a check there.

Erase an attribute family X from the user representation with LEACE (Belrose et al.,
2023), keep the reward model frozen, re-score held-out pairs, and compute the gain share

    GS_X = (Acc(z) - Acc(z with X erased)) / (Acc(z) - Acc(shared BT)).

Two erasure sites:
  * VPL: erase X from z directly                     -> `fit_eraser` + `erase`
  * ICL / PLUS: erase X from hidden states of the history / summary tokens at every
    layer, so the scored tokens only see user info with X removed -> `HiddenStateEraser`,
    with one eraser per frequent token id at each site (`GroupedEraser`)
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np
import torch
from concept_erasure import LeaceEraser, LeaceFitter


def _concept_matrix(y: np.ndarray, kind: str) -> torch.Tensor:
    """LEACE takes the concept as a (n, k) float matrix: one-hot for categorical,
    the raw ratings (centred inside LEACE) for ordinal / continuous attributes."""
    y = np.asarray(y)
    if kind == "categorical":
        classes, idx = np.unique(y, return_inverse=True)
        onehot = np.zeros((len(y), len(classes)), dtype=np.float32)
        onehot[np.arange(len(y)), idx] = 1.0
        return torch.from_numpy(onehot)
    y = y.astype(np.float32)
    return torch.from_numpy(y.reshape(len(y), -1))


def fit_eraser(x: np.ndarray | torch.Tensor, y: np.ndarray, kind: str = "categorical") -> LeaceEraser:
    """Fit a LEACE eraser for concept y on representations x (fit on TRAIN users only).

    Fits in float64: on near-singular x (VPL's z) a float32 fit leaves the class-mean gap
    in low-variance directions, where a linear probe still reads it.
    """
    x = torch.as_tensor(x, dtype=torch.float64)
    return LeaceEraser.fit(x, _concept_matrix(y, kind).double())


def erase(eraser: LeaceEraser, x: np.ndarray | torch.Tensor) -> np.ndarray:
    """Apply a fitted eraser in its own dtype; returns a float32 numpy array shaped like x."""
    with torch.no_grad():
        out = eraser(torch.as_tensor(x, dtype=eraser.proj_left.dtype))
    return out.float().numpy()


def gain_share(acc_personalized: float, acc_erased: float, acc_shared: float,
               min_gain: float = 0.005) -> float:
    """Fraction of the personalization gain that disappears when X is erased.

    Returns NaN when the gain itself is below `min_gain` (0.5 points by default): as on PRISM,
    where the gain is near zero. Report those cells as
    undefined rather than as a huge or negative ratio. A negative gain is undefined too:
    dividing by it would flip the sign of a real drop.
    """
    gain = acc_personalized - acc_shared
    if gain < min_gain:
        return float("nan")
    return (acc_personalized - acc_erased) / gain


MIN_GROUP_TOKENS = 2000  # about twice the hidden size (896), so each group's covariance is estimable
MAX_GROUPS = 256         # each group's fitter holds a d x d float64 covariance: 6 MB at d = 896


def token_groups(batches, vocab_size: int, min_tokens: int = MIN_GROUP_TOKENS,
                 max_groups: int = MAX_GROUPS) -> torch.Tensor:
    """Token id -> group. The most frequent history tokens get their own group; all others share
    the last one."""
    counts = torch.zeros(vocab_size, dtype=torch.long)
    for inputs, mask, _ in batches:
        ids = inputs["input_ids"][mask.bool().to(inputs["input_ids"].device)]
        counts += torch.bincount(ids.cpu(), minlength=vocab_size)
    top = counts.argsort(descending=True)[:max_groups]
    top = top[counts[top] >= min_tokens]
    group_of = torch.full((vocab_size,), len(top), dtype=torch.long)
    group_of[top] = torch.arange(len(top))
    return group_of


@dataclass(frozen=True)
class GroupedEraser:
    """One LEACE eraser per token group.

    A single eraser only equalizes the class means of all history tokens pooled together. Attention
    reads single tokens, so the type can survive, e.g. in how "dog" tokens differ between a chosen
    and a rejected response while the pooled means match (Pets: ICL and PLUS kept all their gain).
    Within each group, its eraser removes that difference too. Groups unseen at fit time are kept.
    """

    group_of: torch.Tensor  # (vocab,) token id -> group
    erasers: dict[int, LeaceEraser]

    def __call__(self, x: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        groups = self.group_of.to(token_ids.device)[token_ids]
        out = x.clone()
        for g, eraser in self.erasers.items():
            sel = groups == g
            if sel.any():
                out[sel] = eraser(x[sel])
        return out


class GroupedFitter:
    """Streams (state, token id, class) observations into one LeaceFitter per token group."""

    def __init__(self, group_of: torch.Tensor, x_dim: int, n_classes: int, device):
        self.group_of, self.x_dim, self.n_classes, self.device = group_of.to(device), x_dim, n_classes, device
        self.fitters: dict[int, LeaceFitter] = {}

    def update(self, x: torch.Tensor, token_ids: torch.Tensor, labels: torch.Tensor) -> None:
        """Add hidden states `x` of the tokens `token_ids`, each labeled with its user's class."""
        groups = self.group_of[token_ids.to(self.device)]
        z = torch.nn.functional.one_hot(labels.long().to(self.device), self.n_classes)
        for g in groups.unique().tolist():
            sel = groups == g
            if g not in self.fitters:
                # float64: the covariance runs over millions of tokens
                self.fitters[g] = LeaceFitter(self.x_dim, self.n_classes, device=self.device,
                                              dtype=torch.float64)
            self.fitters[g].update(x[sel], z[sel])

    def eraser(self) -> GroupedEraser:
        """The fitted erasers, one per token group seen, in float32 on the fitter's device."""
        return GroupedEraser(self.group_of, {g: move_eraser(f.eraser, self.device, torch.float32)
                                             for g, f in self.fitters.items()})


def erasure_sites(decoder) -> list:
    """Every module whose output a scored token can read: the embedding, then each layer.

    The embedding is required. Hooking layers alone leaves layer 0 reading raw history tokens.
    """
    return [decoder.embed_tokens, *decoder.layers]


def move_eraser(eraser: LeaceEraser, device, dtype: torch.dtype) -> LeaceEraser:
    """A copy of the eraser on `device`. LeaceEraser has no `.to()`."""
    def to(t):
        return None if t is None else t.to(device=device, dtype=dtype)

    return replace(eraser, proj_left=to(eraser.proj_left), proj_right=to(eraser.proj_right),
                   bias=to(eraser.bias))


class HiddenStateEraser:
    """Forward hooks that apply per-site LEACE erasers to selected token positions.

    Usage (ICL / PLUS, HF decoder such as Qwen2):
        sites = erasure_sites(decoder)               # embedding + layers
        hse = HiddenStateEraser(sites, erasers)      # {site_idx: LeaceEraser or GroupedEraser}
        with hse.active(position_mask, input_ids):   # mask: bool (batch, seq), True on history
            hidden = decoder(**batch).last_hidden_state

    Positions outside the mask (the prompt and responses being scored) are left untouched;
    they still attend to the (erased) history tokens, which is the point.

    IMPORTANT, correctness: when erasing at every layer, the eraser for layer l must be fit
    on layer-l states computed WITH layers < l already erased. Otherwise layer l sees
    states from a distribution its eraser was never fit on. Fit layer by layer:
    fit layer 0, enable it, collect layer-1 states, fit layer 1, and so on.
    `fit_hidden_state_erasers` does exactly this.
    """

    def __init__(self, layers, erasers: dict[int, LeaceEraser]):
        self.layers = layers
        self.erasers = erasers
        self._mask: torch.Tensor | None = None
        self._token_ids: torch.Tensor | None = None
        self._handles = []

    def _hook(self, layer_idx: int):
        eraser = self.erasers[layer_idx]

        def hook(module, inputs, output):
            nonlocal eraser
            if self._mask is None:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            mask = self._mask.to(hidden.device)
            sel = hidden[mask].float()  # (n_selected, d)
            if isinstance(eraser, GroupedEraser):
                new = eraser(sel, self._token_ids.to(hidden.device)[mask])
            else:
                if eraser.proj_left.device != hidden.device or eraser.proj_left.dtype != torch.float32:
                    eraser = move_eraser(eraser, hidden.device, torch.float32)
                new = eraser(sel)
            erased = hidden.clone()
            erased[mask] = new.to(hidden.dtype)
            if isinstance(output, tuple):
                return (erased, *output[1:])
            return erased

        return hook

    @contextmanager
    def active(self, position_mask: torch.Tensor, token_ids: torch.Tensor | None = None):
        """token_ids (batch, seq) is required when any eraser is a GroupedEraser."""
        self._mask, self._token_ids = position_mask.bool(), token_ids
        self._handles = [
            self.layers[i].register_forward_hook(self._hook(i)) for i in self.erasers
        ]
        try:
            yield self
        finally:
            for h in self._handles:
                h.remove()
            self._handles, self._mask, self._token_ids = [], None, None


@torch.no_grad()
def fit_hidden_state_erasers(decoder, batches, n_classes: int, min_tokens: int = MIN_GROUP_TOKENS,
                             max_groups: int = MAX_GROUPS) -> dict[int, GroupedEraser]:
    """Fit one grouped eraser per site, in order, each on states with all earlier sites erased.

    batches: re-iterable of (decoder kwargs, position mask, class index per example).
    Every masked token is one observation, labeled with its user's class.
    """
    sites = erasure_sites(decoder)
    group_of = token_groups(batches, decoder.embed_tokens.num_embeddings, min_tokens, max_groups)
    erasers: dict[int, GroupedEraser] = {}
    for i, site in enumerate(sites):
        fitter = None
        for inputs, mask, y in batches:
            seen = []

            def grab(module, args, output, seen=seen):
                seen.append(output[0] if isinstance(output, tuple) else output)

            handle = site.register_forward_hook(grab)
            try:
                with HiddenStateEraser(sites, erasers).active(mask, inputs["input_ids"]):
                    decoder(**inputs)
            finally:
                handle.remove()

            hidden = seen[0]
            mask = mask.bool().to(hidden.device)
            labels = torch.as_tensor(y, device=hidden.device).long().repeat_interleave(mask.sum(1))
            if fitter is None:
                fitter = GroupedFitter(group_of, hidden.shape[-1], n_classes, hidden.device)
            fitter.update(hidden[mask], inputs["input_ids"].to(hidden.device)[mask], labels)
        if fitter is None:
            raise ValueError("no batches to fit erasers on")
        erasers[i] = fitter.eraser()
    return erasers

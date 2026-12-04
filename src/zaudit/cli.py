"""Common CLI for stage scripts:  python scripts/train.py --dataset pets --method vpl --seed 0 [key=value ...]"""

from __future__ import annotations

import argparse

from zaudit.config import compose


def stage_config(description: str) -> dict:
    """The composed config for one stage, from --dataset, --method, --seed and key=value overrides."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--dataset", required=True, choices=["pets", "uf_p2", "prism", "prism_planted", "prism_planted_short"])
    ap.add_argument("--method", required=True, choices=["shared_bt", "icl", "plus_untrained", "vpl", "profile", "axes", "type_oracle"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("overrides", nargs="*", help="key=value overrides, e.g. train.lr=1e-5 allow_dirty=true")
    a = ap.parse_args()
    return compose(a.dataset, a.method, a.seed, a.overrides)

"""Config loading: YAML files plus `key=value` overrides from the CLI.

Real runs use `compose` (base <- dataset <- method <- overrides); the smoke test loads one file:
    cfg = load_config("configs/exp/smoke.yaml", overrides=["seed=1", "world.n_users=200"])
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "configs"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _parse_value(raw: str) -> Any:
    """Parse a CLI override value with YAML rules, so `3` -> int, `1e-5` -> float, `true` -> bool."""
    val = yaml.safe_load(raw)
    # yaml reads "1e-5" as a string; coerce numeric-looking strings.
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            return val
    return val


def _set_dotted(cfg: dict, dotted_key: str, value: Any) -> None:
    node = cfg
    *parents, leaf = dotted_key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load a YAML file and apply `key=value` overrides."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        _set_dotted(cfg, key, _parse_value(raw))
    return cfg


def compose(dataset: str, method: str, seed: int, overrides: list[str] | None = None) -> dict:
    """The config for one real run: base.yaml <- dataset/<dataset>.yaml <- method/<method>.yaml
    <- overrides. This is what every stage script uses, so a run is fully named by
    (dataset, method, seed) plus any overrides, which are recorded in config.yaml."""
    cfg: dict = {}
    for part in ("base.yaml", f"dataset/{dataset}.yaml", f"method/{method}.yaml"):
        cfg = _deep_merge(cfg, load_config(CONFIG_ROOT / part))
    cfg["seed"] = seed
    for item in overrides or []:
        key, raw = item.split("=", 1)
        _set_dotted(cfg, key, _parse_value(raw))
    return cfg


def config_hash(cfg: dict, n: int = 8) -> str:
    """Short stable hash of a config, ignoring the seed. Shows when two runs
    meant to share a configuration silently differ."""
    cfg = {k: v for k, v in cfg.items() if k != "seed"}
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:n]

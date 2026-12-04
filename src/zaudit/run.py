"""Run bookkeeping. Every stage script starts with `start_run(...)` and ends with `run.finish(...)`.

What this guarantees for every result reported in the paper:
  * it lives at a predictable path: outputs/<stage>/<dataset>/<method>/seed<k>/
  * next to it: config.yaml (exact config), meta.json (git commit, dirty flag, command,
    host, start/end time, W&B URL), metrics.json (final numbers)
  * all RNGs were seeded
  * the code that produced it is committed (refuses a dirty tree unless allow_dirty=true)

Downstream stages find upstream outputs with `run_dir(...)`, so there are no run IDs to
copy between scripts.
"""

from __future__ import annotations

import json
import os
import platform
import random
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from zaudit.config import config_hash

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = Path(os.environ.get("ZAUDIT_OUTPUTS", REPO_ROOT / "outputs"))


def run_dir(stage: str, dataset: str, method: str, seed: int) -> Path:
    """Canonical output directory for one (stage, dataset, method, seed)."""
    return OUTPUT_ROOT / stage / dataset / method / f"seed{seed}"


def seed_everything(seed: int) -> None:
    """Seed python, numpy, and torch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def git_state() -> dict:
    """Commit, branch and whether the tree is dirty; recorded in every run's meta.json."""
    status = _git("status", "--porcelain", "--untracked-files=all")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),  # includes "unknown": if git failed, we cannot vouch for the tree
    }


@dataclass
class Run:
    """One pipeline run: its config, output directory, meta.json and optional W&B handle."""
    stage: str
    cfg: dict
    dir: Path
    meta: dict = field(default_factory=dict)
    _wandb: object | None = None

    def log(self, metrics: dict, step: int | None = None) -> None:
        """Log intermediate metrics (e.g. training loss) to W&B if enabled."""
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def path(self, name: str) -> Path:
        """A file inside this run's output directory."""
        return self.dir / name

    def scratch(self) -> Path:
        """Throwaway space for upstream code, deleted when the run succeeds. ZAUDIT_SCRATCH moves
        it off a RunPod network volume, which refuses the chmod that HF datasets' cache needs."""
        root = os.environ.get("ZAUDIT_SCRATCH")
        return Path(root) / self.dir.relative_to(OUTPUT_ROOT) if root else self.path("work")

    def finish(self, metrics: dict) -> None:
        """Write final metrics next to the run and close W&B."""
        self.meta["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.meta["status"] = "finished"
        _write_json(self.path("metrics.json"), metrics)
        _write_json(self.path("meta.json"), self.meta)
        if self._wandb is not None:
            self._wandb.log(metrics)  # also as a logged point: summary-only values leave W&B charts empty
            self._wandb.summary.update(metrics)
            self._wandb.finish()
        print(f"[zaudit] finished {self.stage} -> {self.dir}")


def _write_json(path: Path, obj: dict) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def start_run(stage: str, cfg: dict) -> Run:
    """Create the run directory, check git, seed RNGs, start W&B, and save config + meta.

    Expects cfg to contain `dataset.name`, `method.name`, and `seed`.
    """
    dataset, method, seed = cfg["dataset"]["name"], cfg["method"]["name"], int(cfg["seed"])
    git = git_state()
    if git["dirty"] and not cfg.get("allow_dirty", False):
        sys.exit(
            "[zaudit] Uncommitted or untracked files, or git failed (see `git status`). Commit first "
            "(git add <files>, then git commit) so this run is tied to exact code, "
            "or pass allow_dirty=true for throwaway debugging."
        )

    out = run_dir(stage, dataset, method, seed)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    meta = {
        "stage": stage,
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "config_hash": config_hash(cfg),
        "git": git,
        "command": " ".join(sys.argv),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
    }

    wb = None
    if cfg.get("wandb", {}).get("enabled", True) and os.environ.get("WANDB_MODE") != "disabled":
        import wandb

        wb = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "z-audit"),
            entity=os.environ.get("WANDB_ENTITY") or None,
            group=f"{stage}/{dataset}/{method}",  # seeds of one config group together
            name=f"{stage}-{dataset}-{method}-s{seed}",
            job_type=stage,
            tags=[stage, dataset, method, *cfg.get("wandb", {}).get("tags", [])],
            config={**cfg, "git_commit": git["commit"], "config_hash": meta["config_hash"]},
            dir=str(out),
            reinit=True,
        )
        meta["wandb_url"] = wb.url

    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    _write_json(out / "meta.json", meta)
    print(f"[zaudit] {stage} | {dataset} | {method} | seed {seed} | commit {git['commit'][:8]}")
    return Run(stage=stage, cfg=cfg, dir=out, meta=meta, _wandb=wb)

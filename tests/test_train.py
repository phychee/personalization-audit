"""Tests for how scripts/train.py runs upstream code."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "train", Path(__file__).resolve().parents[1] / "scripts/train.py"
)
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)

PRINT_ENV = "import os; print(os.environ['PATH'].split(os.pathsep)[0]); print(os.environ.get('EXTRA', ''))"


class FakeRun:
    def __init__(self, tmp_path):
        self.dir = tmp_path

    def path(self, name):
        return self.dir / name


def test_call_puts_upstream_venv_first_on_path(tmp_path):
    train.call(FakeRun(tmp_path), [Path(sys.executable), "-c", PRINT_ENV], cwd=tmp_path, env={"EXTRA": "x"})
    first, extra = (tmp_path / "train.log").read_text().splitlines()
    assert first == os.path.dirname(sys.executable)
    assert extra == "x"


def test_call_raises_and_keeps_log_on_failure(tmp_path):
    cmd = [Path(sys.executable), "-c", "import sys; print('upstream broke'); sys.exit(3)"]
    with pytest.raises(subprocess.CalledProcessError):
        train.call(FakeRun(tmp_path), cmd, cwd=tmp_path, env={})
    assert "upstream broke" in (tmp_path / "train.log").read_text()


def write_export(path, split, pair_ids):
    n = len(pair_ids)
    np.savez(path / f"{split}.npz", pair_id=np.array(pair_ids),
             reward_chosen=np.arange(n, dtype=float)[:, None], reward_rejected=np.zeros((n, 1)))


def test_vpl_training_rows_are_the_ones_vpl_kept(tmp_path):
    write_export(tmp_path, "train", ["t2", "t0"])  # VPL dropped t1 (too long) and reordered
    rows = pd.DataFrame({"pair_id": ["t0", "t1", "t2"]})
    kept, chosen, rejected = train.export_rewards(tmp_path, "train", rows)
    assert kept.pair_id.tolist() == ["t0", "t2"]
    assert chosen.tolist() == [1.0, 0.0] and rejected.tolist() == [0.0, 0.0]


def test_vpl_missing_test_row_raises(tmp_path):
    write_export(tmp_path, "test", ["p0"])
    with pytest.raises(ValueError, match="lacks 1 rows"):
        train.export_rewards(tmp_path, "test", pd.DataFrame({"pair_id": ["p0", "p1"]}))

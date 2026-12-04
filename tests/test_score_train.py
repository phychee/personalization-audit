"""scripts/score_train.py refuses what it cannot score."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "score_train", Path(__file__).resolve().parents[1] / "scripts/score_train.py"
)
score_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score_train)


def test_vpl_is_refused_before_any_run_starts():
    cfg = {"dataset": {"name": "uf_p2"}, "method": {"name": "vpl"}, "seed": 0}
    with pytest.raises(SystemExit, match="retrain"):
        score_train.main(cfg)


def test_a_missing_train_run_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(score_train, "run_dir", lambda *a: tmp_path / "absent")
    cfg = {"dataset": {"name": "uf_p2"}, "method": {"name": "icl"}, "seed": 0}
    with pytest.raises(FileNotFoundError, match="no finished run"):
        score_train.main(cfg)

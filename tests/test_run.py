"""Tests for the dirty-tree check, against throwaway git repos. Run with `make test`."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from zaudit import run

GITIGNORE = Path(__file__).resolve().parents[1] / ".gitignore"
CFG = {"dataset": {"name": "d"}, "method": {"name": "m"}, "seed": 0, "wandb": {"enabled": False}}


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A clean one-commit repo with the project's .gitignore, isolated from user git config."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    path = tmp_path / "repo"
    path.mkdir()
    shutil.copy(GITIGNORE, path / ".gitignore")
    (path / "code.py").write_text("x = 1\n")
    git(path, "init", "-q")
    git(path, "add", ".")
    git(path, "-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-qm", "init")
    monkeypatch.setattr(run, "REPO_ROOT", path)
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path / "outputs")
    return path


def test_clean_tree_is_clean(repo):
    assert run.git_state()["dirty"] is False


def test_modified_file_is_dirty(repo):
    (repo / "code.py").write_text("x = 2\n")
    assert run.git_state()["dirty"] is True


def test_staged_file_is_dirty(repo):
    (repo / "code.py").write_text("x = 2\n")
    git(repo, "add", "code.py")
    assert run.git_state()["dirty"] is True


def test_deleted_file_is_dirty(repo):
    (repo / "code.py").unlink()
    assert run.git_state()["dirty"] is True


@pytest.mark.parametrize("name", ["new.py", "new_dir/new.py", "src/logs/new.py"])
def test_untracked_file_is_dirty(repo, name):
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text("x = 1\n")
    assert run.git_state()["dirty"] is True


def test_untracked_file_is_dirty_even_if_git_config_hides_it(repo):
    git(repo, "config", "status.showUntrackedFiles", "no")
    (repo / "new.py").write_text("x = 1\n")
    assert run.git_state()["dirty"] is True


@pytest.mark.parametrize("name", ["outputs/run/metrics.json", "logs/job.log"])
def test_ignored_file_is_clean(repo, name):
    (repo / name).parent.mkdir(parents=True)
    (repo / name).write_text("generated\n")
    assert run.git_state()["dirty"] is False


@pytest.mark.parametrize("name", ["outputs", "data", "logs"])
def test_symlink_to_volume_is_clean(repo, tmp_path, name):
    (tmp_path / "volume").mkdir()
    try:
        (repo / name).symlink_to(tmp_path / "volume", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not permitted here (Windows without developer mode)")
    assert run.git_state()["dirty"] is False


def test_not_a_repo_is_dirty(repo, tmp_path, monkeypatch):
    (tmp_path / "plain").mkdir()
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path / "plain")
    assert run.git_state()["dirty"] is True


def test_failed_status_is_dirty(repo):
    (repo / ".git" / "index").write_bytes(b"corrupt")
    assert run.git_state()["dirty"] is True


def test_missing_git_is_dirty(repo, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert run.git_state()["dirty"] is True


def test_start_run_accepts_clean_tree(repo):
    started = run.start_run("stage", CFG)
    assert json.loads(started.path("meta.json").read_text())["git"]["dirty"] is False


def test_start_run_refuses_untracked_file(repo):
    (repo / "new.py").write_text("x = 1\n")
    with pytest.raises(SystemExit, match="git add"):
        run.start_run("stage", CFG)
    assert not run.OUTPUT_ROOT.exists()


def test_start_run_refuses_when_git_fails(repo):
    (repo / ".git" / "index").write_bytes(b"corrupt")
    with pytest.raises(SystemExit, match="git failed"):
        run.start_run("stage", CFG)
    assert not run.OUTPUT_ROOT.exists()


def test_scratch_defaults_to_run_dir(repo, monkeypatch):
    monkeypatch.delenv("ZAUDIT_SCRATCH", raising=False)
    started = run.start_run("stage", CFG)
    assert started.scratch() == started.path("work")


def test_scratch_moves_under_zaudit_scratch(repo, tmp_path, monkeypatch):
    monkeypatch.setenv("ZAUDIT_SCRATCH", str(tmp_path / "scratch"))
    started = run.start_run("stage", CFG)
    assert started.scratch() == tmp_path / "scratch" / "stage" / "d" / "m" / "seed0"


def test_allow_dirty_runs_and_records_dirty(repo):
    (repo / "new.py").write_text("x = 1\n")
    started = run.start_run("stage", {**CFG, "allow_dirty": True})
    assert json.loads(started.path("meta.json").read_text())["git"]["dirty"] is True


class FakeWandb:
    """Records what a run sends to W&B."""

    def __init__(self):
        self.logged, self.summary, self.finished = [], {}, False

    def log(self, metrics, step=None):
        self.logged.append(metrics)

    def finish(self):
        self.finished = True


def test_finish_logs_final_metrics_as_a_point_and_in_the_summary(repo):
    started = run.start_run("stage", CFG)
    fake = FakeWandb()
    started._wandb = fake
    started.finish({"acc_test": 0.6, "acc_train": 0.9})
    assert fake.logged == [{"acc_test": 0.6, "acc_train": 0.9}]  # a point, so W&B charts are not empty
    assert fake.summary == {"acc_test": 0.6, "acc_train": 0.9}
    assert fake.finished
    assert json.loads(started.path("metrics.json").read_text())["acc_train"] == 0.9

"""extract_z: extract the user representation z from a trained model.

Reads:   outputs/train/<dataset>/<method>/seed<k>/checkpoint
Writes:  outputs/extract_z/<dataset>/<method>/seed<k>/
           z.npy            (n_users, d) float32, row i <-> users.parquet row i
           users.parquet    user_id, split (probe_train / probe_test), + attribute columns

(erase refits per-layer states itself: each layer's depend on the erasers before it.)

How z is read (paper Sec. 2, Table 1), at the last layer:
  icl            mean of RM hidden states over history tokens
  plus_untrained mean of RM hidden states over summary tokens
  vpl            encoder posterior mean
  axes           the user's fitted axis weights w (zaudit.axes)
Probe/eraser train and test users must be DISJOINT (paper Sec. 3.2).
"""
import numpy as np

from zaudit import pipeline
from zaudit.cli import stage_config
from zaudit.reward_model import RewardModel, span_prefix
from zaudit.run import run_dir, start_run

USER_COLUMNS = ["user_id", "history_id", "question_set", "split", "user_type", "type_known"]


def user_columns(cfg: dict) -> list[str]:
    """USER_COLUMNS plus every family's columns (PRISM: gender, ..., sp_*, topic)."""
    families = [c for spec in cfg["dataset"]["families"].values() for c in pipeline.family_columns(spec)]
    return USER_COLUMNS + [c for c in families if c not in USER_COLUMNS]


def main(cfg: dict) -> None:
    """Read z for every user from the trained model and save it with the users' attributes."""
    assert cfg["method"]["has_z"], "shared_bt has no z to extract"
    dataset, method = cfg["dataset"]["name"], cfg["method"]["name"]
    ckpt = pipeline.finished(run_dir("train", dataset, method, cfg["seed"])) / "checkpoint"
    users = pipeline.probe_users(pipeline.load_examples(dataset))
    summaries = pipeline.load_summaries(dataset, method)
    run = start_run("extract_z", cfg)

    if method in ("vpl", "axes"):  # both export z per row
        parts = []
        for split, export in (("probe_train", "train"), ("probe_test", "test")):
            pairs = users[users.split == split].pair_id.tolist()
            parts.append(pipeline.load_vpl_export(ckpt, export, pairs)["z"])
        z = np.concatenate(parts)  # probe_users lists probe_train first
    else:
        model = RewardModel.load(ckpt)
        items = pipeline.encode_side(model.tokenizer, users, method, summaries, "chosen")
        z = model.mean_states([span_prefix(*item) for item in items])

    np.save(run.path("z.npy"), z.astype(np.float32))
    users[user_columns(cfg)].to_parquet(run.path("users.parquet"))
    run.finish({"n_users": len(users), "z_dim": z.shape[1]})


if __name__ == "__main__":
    main(stage_config(__doc__.splitlines()[0]))

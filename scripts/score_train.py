"""score_train: score the training pairs with an already-trained reward model.

Reads:   outputs/train/<dataset>/<method>/seed<k>/checkpoint/
Writes:  outputs/score_train/<dataset>/<method>/seed<k>/
           predictions_train.parquet    one row per training pair, as train.py's predictions_test
           metrics.json                 acc_train

For runs trained before train.py scored its own training pairs. Training accuracy next to
test accuracy shows whether a model memorized its training users. shared BT, ICL and
PLUS-untrained only: VPL's old exports lack training rewards, so VPL must be retrained.
"""
from zaudit import pipeline
from zaudit.cli import stage_config
from zaudit.reward_model import RewardModel
from zaudit.run import run_dir, start_run
from zaudit.stats import pair_accuracy


def main(cfg: dict) -> None:
    """Score the training pairs with the run's saved checkpoint and write per-pair predictions."""
    dataset, method, seed = cfg["dataset"]["name"], cfg["method"]["name"], cfg["seed"]
    if method == "vpl":
        raise SystemExit("VPL: retrain with scripts/train.py, which now exports training rewards")
    trained = pipeline.finished(run_dir("train", dataset, method, seed))
    train, _ = pipeline.fit_and_eval_rows(pipeline.load_examples(dataset), tune=False)
    summaries = pipeline.load_summaries(dataset, method)

    run = start_run("score_train", cfg)
    model = RewardModel.load(trained / "checkpoint")
    rewards = [model.rewards(pipeline.encode_side(model.tokenizer, train, method, summaries, side))
               for side in ("chosen", "rejected")]
    preds = pipeline.predictions(train, *rewards)
    preds.to_parquet(run.path("predictions_train.parquet"))
    run.finish({"acc_train": pair_accuracy(preds), "n_scored_train": len(preds)})


if __name__ == "__main__":
    main(stage_config(__doc__.splitlines()[0]))

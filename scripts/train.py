"""train: train (reproduce) one reward model.

Reads:   data/processed/<dataset>/examples.parquet; summaries (PLUS-untrained), embeddings (VPL)
Writes:  outputs/train/<dataset>/<method>/seed<k>/
           checkpoint/                  model weights (gitignored; keep on RunPod volume)
           predictions_test.parquet     ONE ROW PER TEST PAIR: pipeline.PRED_COLUMNS, p, label
           predictions_train.parquet    the same for the training pairs, to compare training
                                        with test accuracy (memorization); final runs only
           metrics.json                 acc_test, acc_train

Choosing epochs (and VPL's lr) never touches test:
    python scripts/train.py --dataset pets --method icl tune=true train.epochs=4
writes outputs/tune_e4_lr9e-06/... with acc_val.

Per-pair predictions (not just accuracy) let make_tables compute user-level bootstrap CIs
and subset accuracies without rerunning anything.
"""
import json
import os
import shutil
import subprocess

import numpy as np
from transformers import AutoTokenizer

from zaudit import axes, pipeline
from zaudit.cli import stage_config
from zaudit.reward_model import MAX_LEN, RewardModel
from zaudit.run import REPO_ROOT, run_dir, start_run
from zaudit.stats import pair_accuracy

PLUS = REPO_ROOT / "third_party/plus"
VPL = REPO_ROOT / "third_party/vpl"


def call(run, cmd: list, cwd, env: dict) -> None:
    """Run upstream code as if its venv were active, keeping its output in the run directory.
    DeepSpeed compiles its fused Adam on first use and needs the venv's ninja on PATH."""
    path = {"PATH": os.path.dirname(cmd[0]) + os.pathsep + os.environ.get("PATH", "")}
    with open(run.path("train.log"), "w") as log:
        subprocess.run([str(c) for c in cmd], cwd=cwd, env={**os.environ, **path, **env},
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def train_plus(run, cfg, params, train, evals, summaries) -> dict:
    """shared BT, ICL, PLUS-untrained: upstream train_rm, then our scorer on each of `evals`.
    Returns {name: (rows, reward_chosen, reward_rejected)}."""
    method, work = cfg["method"]["name"], run.scratch().resolve()
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "train.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in pipeline.train_rm_rows(train, method, summaries))

    ckpt = run.path("checkpoint").resolve()
    call(run, [
        PLUS / ".venv/bin/python", "-m", "deepspeed.launcher.runner", "--num_gpus", 1,
        "--module", "openrlhf.cli.train_rm",
        "--pretrain", cfg["model"]["reward_model"],
        "--dataset", work / "train.jsonl",
        "--apply_chat_template", "--chosen_key", "chosen", "--rejected_key", "rejected",
        "--save_path", ckpt,
        "--max_len", MAX_LEN,
        "--max_epochs", params["epochs"],
        "--learning_rate", params["lr"],
        "--train_batch_size", params["batch_size"],
        "--micro_train_batch_size", 2,
        "--max_norm", params["max_norm"],
        "--lr_warmup_ratio", params["warmup_ratio"],
        "--seed", cfg["seed"],
        "--bf16", "--flash_attn", "--gradient_checkpointing",
    ], cwd=work, env={"HF_DATASETS_CACHE": str(work / "hf_cache")})

    model = RewardModel.load(ckpt)
    return {name: (df, *(model.rewards(pipeline.encode_side(model.tokenizer, df, method, summaries, side))
                         for side in ("chosen", "rejected")))
            for name, df in evals.items()}


def train_vpl(run, cfg, params, train, test, evals) -> dict:
    """VPL: the patched upstream script, which exports z, rewards and its decoder for both splits.
    Returns {name: (rows, reward_chosen, reward_rejected)} for each of `evals`."""
    dataset, work = cfg["dataset"]["name"], run.scratch().resolve()
    cache = pipeline.finished(run_dir("embed_history", dataset, "vpl", 0))
    with open(cache / "texts.jsonl", encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f]
    vectors = np.load(cache / "embeddings.npy")
    embeddings = {t: [round(x, 6) for x in v.tolist()] for t, v in zip(texts, vectors)}

    for split, df in (("train", train), ("test", test)):
        files = {}
        try:
            for sub, row in pipeline.vpl_rows(df, embeddings):
                if sub not in files:
                    (work / "data" / sub).mkdir(parents=True, exist_ok=True)
                    files[sub] = open(work / "data" / sub / f"{split}.jsonl", "w", encoding="utf-8")  # noqa: SIM115
                files[sub].write(json.dumps(row) + "\n")
        finally:
            for f in files.values():
                f.close()

    which = {"pets": ["--data_subset", "both"],
             "uf_p2": ["--data_subset", "all", "--other_subsets", "84"],
             "prism": ["--data_subset", "8", "--other_subsets", "84"]}[dataset]  # VPL_SUBDIR
    export = run.path("checkpoint").resolve()
    call(run, [
        VPL / ".venv/bin/python", "-m", "hidden_context.train_llm_vae_preference_model",
        "--model_name", cfg["model"]["reward_model"],
        "--data_path", work / "data", *which,
        "--reward_model_type", "vae",
        "--log_dir", work / "logs",
        "--export_path", export,
        "--num_train_epochs", params["epochs"],
        "--learning_rate", params["lr"],
        "--per_device_train_batch_size", 4,
        "--gradient_accumulation_steps", params["batch_size"] // 4,
        "--latent_dim", 512, "--hidden_dim", 512,
        "--use_annealing", "True",
        "--kl_loss_weight", cfg["dataset"]["vpl_kl_loss_weight"],
        "--fixed_contexts", "True",
        "--use_last_token_embedding", "True",
        "--max_length", MAX_LEN,
        "--seed", cfg["seed"],
    ], cwd=VPL, env={"WANDB_MODE": "disabled", "HF_DATASETS_CACHE": str(work / "hf_cache")})

    return {name: export_rewards(export, "train" if name == "train" else "test", df) for name, df in evals.items()}


def train_axes(run, cfg, params, train, evals) -> dict:
    """Shared reward + per-user axes (zaudit.axes), our own training loop. The export holds, per
    split, each pair's s and phi, its user's w (= z) and the rewards, in VPL's export layout."""
    method = cfg["method"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["reward_model"])
    model = axes.AxesRewardModel.from_pretrained(cfg["model"]["reward_model"], method["k"]).to("cuda")
    model.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    items = [axes.row_items(tokenizer, r) for r in train.itertuples()]
    axes.fit(model, items, tokenizer.pad_token_id, params, method, cfg["seed"], run.log)

    export = run.path("checkpoint")
    model.save(export, tokenizer)
    result = {}
    for name, df in evals.items():
        split = "train" if name == "train" else "test"
        np.savez(export / f"{split}.npz",
                 **axes.export_rows(model, tokenizer, df, method["prior"], method["newton_steps"]))
        result[name] = export_rewards(export, split, df)
    return result


def export_rewards(export, split: str, df) -> tuple:
    """(rows, reward_chosen, reward_rejected) from a VPL or axes export. VPL drops training pairs
    longer than max_length, so training rows are the ones it trained on; a missing test row is
    an error."""
    if split == "train":
        with np.load(export / "train.npz") as f:
            df = df[df.pair_id.isin(set(f["pair_id"]))]
    out = pipeline.load_vpl_export(export, split, df.pair_id.tolist())
    return df, out["reward_chosen"][:, 0], out["reward_rejected"][:, 0]


def main(cfg: dict) -> None:
    """Train one reward model (or a tuning run) and write its per-pair predictions and metrics."""
    dataset, method = cfg["dataset"]["name"], cfg["method"]["name"]
    tune = cfg.get("tune", False)
    params = pipeline.train_params(cfg)
    train, test = pipeline.fit_and_eval_rows(pipeline.load_examples(dataset), tune)
    summaries = pipeline.load_summaries(dataset, method)

    # tuning runs get their own stage name, so they can never be aggregated as results
    stage = f"tune_e{params['epochs']}_lr{params['lr']:g}" if tune else "train"
    run = start_run(stage, cfg)
    split = "val" if tune else "test"
    evals = {split: test} if tune else {split: test, "train": train}  # tuning skips the extra pass
    if method == "vpl":
        rewards = train_vpl(run, cfg, params, train, test, evals)
    elif method == "axes":
        rewards = train_axes(run, cfg, params, train, evals)
    else:
        rewards = train_plus(run, cfg, params, train, evals, summaries)

    metrics = {}
    for name, (rows, chosen, rejected) in rewards.items():
        preds = pipeline.predictions(rows, chosen, rejected)
        preds.to_parquet(run.path(f"predictions_{name}.parquet"))
        metrics[f"acc_{name}"] = pair_accuracy(preds)
        metrics[f"n_scored_{name}"] = len(preds)
    shutil.rmtree(run.scratch(), ignore_errors=True)  # inlined inputs and caches, about 1 GB
    if tune:
        shutil.rmtree(run.path("checkpoint"), ignore_errors=True)
    run.finish({**metrics, "n_train": len(train), "n_eval": len(test), **params})


if __name__ == "__main__":
    main(stage_config(__doc__.splitlines()[0]))

"""erase (secondary use test): LEACE-erase each family, keep the RM frozen, re-score test pairs.

Reads:   extract_z outputs (z / per-layer hidden states, users), train checkpoint
Writes:  outputs/erase/<dataset>/<method>/seed<k>/
           predictions_erased_<family>.parquet   same schema as train's predictions
           probes_erased.csv                     family, probe (linear / mlp), score, control,
                                                 selectivity of z read with the eraser on

  vpl:          erasure.fit_eraser on z (probe_train users) -> erasure.erase -> rescore
  icl / plus:   erasure.HiddenStateEraser, erasers fit layer by layer (see its docstring)

The erased-z probes check the eraser itself: the linear probe should sit near chance (else the
eraser is broken); an MLP probe above chance means the family survives nonlinearly.

Pets check: erasing `type` must remove >= 80% of the gain. It passes for VPL only, so erasure
runs for VPL on UF-P2 and PRISM, and resample is the use test (docs/DECISIONS.md, Methods).
"""
import numpy as np
import pandas as pd
import torch

from zaudit import pipeline
from zaudit.cli import stage_config
from zaudit.erasure import erase, fit_eraser, fit_hidden_state_erasers, gain_share
from zaudit.probes import probe_score
from zaudit.reward_model import RewardModel, collate, span_prefix
from zaudit.run import run_dir, start_run
from zaudit.stats import pair_accuracy

BATCH = 8
PROBES = ("linear", "mlp")


def rescore_vpl(ckpt, z_dir, test, spec: dict) -> tuple:
    """(rewards chosen, rewards rejected, z of every probe user), all with the eraser on."""
    z, users = np.load(z_dir / "z.npy"), pd.read_parquet(z_dir / "users.parquet")
    y, known = pipeline.family_labels(users, spec)
    fit = known & (users.split == "probe_train").to_numpy()
    eraser = fit_eraser(z[fit], y[fit], spec["kind"])
    out = pipeline.load_vpl_export(ckpt, "test", test.pair_id.tolist())
    rewards = pipeline.vpl_decoder(torch.load(ckpt / "decoder.pt", map_location="cpu", weights_only=True))
    z_erased = erase(eraser, out["z"])
    return (rewards(out["embedding_chosen"], z_erased), rewards(out["embedding_rejected"], z_erased),
            erase(eraser, z))


def rescore_hidden(ckpt, cfg, df, test, summaries, spec: dict) -> tuple:
    """(rewards chosen, rewards rejected, z of every probe user), all with the erasers on.
    Probe users come in `probe_users` order, as in extract_z's users.parquet."""
    if spec["kind"] != "categorical":
        raise NotImplementedError("hidden-state erasers take categorical families only")
    method = cfg["method"]["name"]
    model = RewardModel.load(ckpt)
    users = pipeline.sample_fit_users(df, cfg["audit"]["max_fit_histories"], cfg["seed"])
    labels, known = pipeline.family_labels(users, spec)
    users = users[known]
    y = np.unique(labels[known].astype(str), return_inverse=True)[1]
    items = [span_prefix(*item)
             for item in pipeline.encode_side(model.tokenizer, users, method, summaries, "chosen")]
    order = np.argsort([len(ids) for ids, _ in items])
    batches = []
    for start in range(0, len(order), BATCH):
        idx = order[start : start + BATCH]
        inputs, mask = collate([items[i] for i in idx], model.tokenizer.pad_token_id, model.device)
        batches.append((inputs, mask, y[idx]))
    erasers = fit_hidden_state_erasers(model.decoder, batches, n_classes=int(y.max()) + 1)
    rewards = tuple(
        model.rewards(pipeline.encode_side(model.tokenizer, test, method, summaries, side),
                      erasers=erasers, batch_size=BATCH)
        for side in ("chosen", "rejected"))
    probe_items = pipeline.encode_side(model.tokenizer, pipeline.probe_users(df), method, summaries, "chosen")
    z = model.mean_states([span_prefix(*item) for item in probe_items], erasers=erasers, batch_size=BATCH)
    return (*rewards, z)


def probe_erased(z, users: pd.DataFrame, spec: dict, cfg: dict) -> list[dict]:
    """The paper Sec. 3.2 probes, linear and MLP, on z read with the eraser on."""
    y, known = pipeline.family_labels(users, spec)
    tr, te = known & (users.split == "probe_train").to_numpy(), known & (users.split == "probe_test").to_numpy()
    return [{"probe": model, "kind": spec["kind"],
             **probe_score(z[tr], y[tr], z[te], y[te], kind=spec["kind"],
                           n_control=cfg["audit"]["probe_n_control"], seed=cfg["seed"], model=model)}
            for model in PROBES]


def main(cfg: dict) -> None:
    """Erase each family with LEACE, re-score the test pairs, and probe the erased z."""
    dataset, method, seed = cfg["dataset"]["name"], cfg["method"]["name"], cfg["seed"]
    assert cfg["method"]["has_z"], "shared_bt has no z to erase"
    trained = pipeline.finished(run_dir("train", dataset, method, seed))
    shared = pipeline.finished(run_dir("train", dataset, "shared_bt", seed))
    z_dir = pipeline.finished(run_dir("extract_z", dataset, method, seed))
    df = pipeline.load_examples(dataset)
    test = df[df.split == "test"]
    summaries = pipeline.load_summaries(dataset, method)
    acc = {name: pair_accuracy(pd.read_parquet(path / "predictions_test.parquet"))
           for name, path in (("personalized", trained), ("shared", shared))}

    users = pd.read_parquet(z_dir / "users.parquet")
    run = start_run("erase", cfg)
    metrics = {f"acc_{name}": value for name, value in acc.items()}
    probe_rows = []
    for family, spec in cfg["dataset"]["families"].items():
        if method == "vpl":
            *rewards, z_erased = rescore_vpl(trained / "checkpoint", z_dir, test, spec)
        else:
            *rewards, z_erased = rescore_hidden(trained / "checkpoint", cfg, df, test, summaries, spec)
        if len(z_erased) != len(users):
            raise ValueError(f"{len(z_erased)} erased z for {len(users)} users in {z_dir}")
        for row in probe_erased(z_erased, users, spec, cfg):
            probe_rows.append({"family": family, **row})
            metrics[f"sel_erased_{family}_{row['probe']}"] = row["selectivity"]
        preds = pipeline.predictions(test, *rewards)
        preds.to_parquet(run.path(f"predictions_erased_{family}.parquet"))
        metrics[f"acc_erased_{family}"] = pair_accuracy(preds)
        metrics[f"gs_{family}"] = gain_share(acc["personalized"], metrics[f"acc_erased_{family}"],
                                             acc["shared"], cfg["audit"]["min_gain_for_share"])
    pd.DataFrame(probe_rows).to_csv(run.path("probes_erased.csv"), index=False)
    run.finish(metrics)
    print(metrics)


if __name__ == "__main__":
    main(stage_config(__doc__.splitlines()[0]))

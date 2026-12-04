"""resample ("What does the reward model use?", paper Sec. 3.3): re-score with donors' user info.

Swaps each test user's history / summary / z for donors'.

Reads:   train checkpoint and test predictions (method and shared_bt, same seed)
Writes:  outputs/resample/<dataset>/<method>/seed<k>/
           predictions_resampled_<family>.parquet   one row per (test pair, donor):
               train's prediction columns + donor_id, donor_class, w_resampled, w_control
           predictions_lookalike.parquet            the same for the residual arm: donors match
               the user on every family; columns + donor_id, weight

  icl:   the donor's history in the prompt
  plus:  the donor's summary
  vpl:   the donor's z, with the pair's own response embeddings
  axes:  the donor's axis weights w, with the pair's own shared reward and axes
  profile (PRISM reference, no z): the donor's survey answers
  type_oracle (UF-P2 reference, no z): the donor's type

Donors come from the test users and must share the family's `match` columns
(configs/dataset/<dataset>.yaml); see zaudit.resample for the two arms and GS_X. Users
without donors (missing labels, one-class cells) are left out of every accuracy, and
metrics.json records the covered share as coverage_<family> (coverage_lookalike, residual).
Gate: on Pets, resampling `type` must remove >= 80% of the gain for every method.
"""
import numpy as np
import pandas as pd
import torch

from zaudit import pipeline
from zaudit.cli import stage_config
from zaudit.erasure import gain_share
from zaudit.resample import (
    arms,
    donors,
    lookalikes,
    resample_share,
    weighted_accuracy,
    with_donor_inputs,
)
from zaudit.reward_model import RewardModel
from zaudit.run import run_dir, start_run
from zaudit.stats import pair_accuracy

BATCH = 8


def score(ckpt, method: str, test: pd.DataFrame, rows: pd.DataFrame, summaries: dict) -> tuple:
    """Rewards (chosen, rejected) of each (pair, donor) row, with the donor's user information."""
    if method in ("vpl", "axes"):
        out = pipeline.load_vpl_export(ckpt, "test", test.pair_id.tolist())
        z_of = dict(zip(test.user_id, out["z"]))
        pair = rows.pair_id.map({p: i for i, p in enumerate(test.pair_id)}).to_numpy()
        z = np.stack(rows.donor_id.map(z_of).to_numpy())
        if method == "axes":  # r = s + w . phi, with the donor's w
            return tuple(out[f"shared_{side}"][pair] + (out[f"axes_{side}"][pair] * z).sum(1)
                         for side in ("chosen", "rejected"))
        rewards = pipeline.vpl_decoder(torch.load(ckpt / "decoder.pt", map_location="cpu", weights_only=True))
        return rewards(out["embedding_chosen"][pair], z), rewards(out["embedding_rejected"][pair], z)
    model = RewardModel.load(ckpt)
    return tuple(model.rewards(pipeline.encode_side(model.tokenizer, rows, method, summaries, side),
                               batch_size=BATCH)
                 for side in ("chosen", "rejected"))


def main(cfg: dict) -> None:
    """Re-score the test pairs with donors' user information, per family and for lookalikes."""
    dataset, method, seed = cfg["dataset"]["name"], cfg["method"]["name"], cfg["seed"]
    has_info = cfg["method"]["has_z"] or method in ("profile", "type_oracle")
    assert has_info, "shared_bt has no user information to resample"
    trained = pipeline.finished(run_dir("train", dataset, method, seed))
    shared = pipeline.finished(run_dir("train", dataset, "shared_bt", seed))
    df = pipeline.load_examples(dataset)
    test = df[df.split == "test"].reset_index(drop=True)
    users = test.drop_duplicates("user_id").set_index("user_id")
    summaries = pipeline.load_summaries(dataset, method)
    base = {name: pd.read_parquet(path / "predictions_test.parquet")
            for name, path in (("personalized", trained), ("shared", shared))}

    def swap(table: pd.DataFrame, keep: list[str], name: str) -> pd.DataFrame:
        """Score every test pair with each of its user's donors; keep the donor table's columns."""
        # the pair stays; the user information is the donor's
        rows = with_donor_inputs(test.merge(table, on="user_id"), users, method)
        preds = pipeline.predictions(rows, *score(trained / "checkpoint", method, test, rows, summaries))
        preds = preds.assign(**{c: rows[c].to_numpy() for c in keep})
        preds.to_parquet(run.path(f"predictions_{name}.parquet"))
        return preds

    run = start_run("resample", cfg)
    metrics = {f"acc_{name}": pair_accuracy(d) for name, d in base.items()}
    min_gain, n_donors = cfg["audit"]["min_gain_for_share"], cfg["audit"]["resample_donors"]
    families = cfg["dataset"]["families"]
    for family, spec in families.items():
        if "match" not in spec:
            raise ValueError(f"set families.{family}.match in configs/dataset/{dataset}.yaml first")
        table = donors(users.reset_index(), spec["column"], spec["match"], n_donors, seed, spec["kind"])
        covered = set(table.user_id)
        metrics[f"coverage_{family}"] = len(covered) / len(users)
        preds = swap(table, ["donor_id", "donor_class", "w_resampled", "w_control"], f"resampled_{family}")
        accs = {**{name: pair_accuracy(d[d.user_id.isin(covered)]) for name, d in base.items()},
                **{name: weighted_accuracy(d) for name, d in arms(preds).items()}}
        metrics.update({f"acc_{name}_{family}": accs[name] for name in ("control", "resampled")})
        metrics[f"gs_{family}"] = resample_share(accs, min_gain)

    # Residual: swap in a lookalike who matches the user on every family at once
    table = lookalikes(users.reset_index(), families, n_donors, seed)
    covered = set(table.user_id)
    metrics["coverage_lookalike"] = len(covered) / len(users)
    preds = swap(table, ["donor_id", "weight"], "lookalike")
    accs = {name: pair_accuracy(d[d.user_id.isin(covered)]) for name, d in base.items()}
    metrics["acc_lookalike"] = weighted_accuracy(preds)
    metrics["residual"] = gain_share(accs["personalized"], metrics["acc_lookalike"], accs["shared"], min_gain)
    run.finish(metrics)
    print(metrics)


if __name__ == "__main__":
    main(stage_config(__doc__.splitlines()[0]))

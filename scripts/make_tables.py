"""make_tables: collect every run into the small tables the paper reads.

Reads:   outputs/train/**/predictions_test.parquet, predictions_train.parquet
         outputs/score_train/**/predictions_train.parquet  (runs trained before train.py scored train)
         outputs/probe/**/probes.csv
         outputs/erase/**/predictions_erased_*.parquet, probes_erased.csv
         outputs/resample/**/predictions_resampled_*.parquet, predictions_lookalike.parquet
         outputs/summarize/uf_p2/plus_untrained/seed0/generations.jsonl  (raw-history reference)
Writes:  results/accuracy.csv      dataset, method, subset, accuracy pooled over seeds, user-bootstrap CI
         results/train_accuracy.csv  training vs test accuracy per subset, same seeds: a large
                                   gap means the model memorized its training users
         results/gains.csv         dataset, method, subset, gain over shared BT, paired CI (agree / disagree)
         results/probes.csv        dataset, method, family, selectivity mean +- CI over seeds
         results/probes_erased.csv the same per probe (linear / mlp), on z with the eraser on
         results/gain_shares.csv   dataset, method, family, LEACE gain share, CI, Pets check
         results/resample_shares.csv  the same by resample ablation, + control / resampled accuracy
                                   and their change (resampled - control, CI): Sec. 3.3's headline;
                                   share of pairs whose preference the swap flips, per arm, and
                                   the difference (CI): read but no net benefit vs ignored;
                                   flip_full_use: flips of a model that reads the type perfectly
                                   from the history (type family only)
         results/residual.csv      dataset, method, share of the gain lost to a lookalike swap, CI,
                                   and the change (lookalike - personalized, CI)
         results/raw_history_reference.csv   UF-P2: can the 3B model read the type off the history
These CSVs are COMMITTED to git. Figures and LaTeX tables are made only from them.
Only finished runs from a clean tree are read.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from zaudit.config import CONFIG_ROOT, load_config
from zaudit.erasure import gain_share
from zaudit.resample import arms, resample_share, weighted_accuracy
from zaudit.run import OUTPUT_ROOT, REPO_ROOT
from zaudit.stats import accuracy_bootstrap

SUBSETS = {
    "all": lambda d: d,
    "disagree": lambda d: d[d.disagree],
    "agree": lambda d: d[~d.disagree],
    "target_not_in_history": lambda d: d[~d.target_in_history],
}


def clean_runs(outputs: Path, stage: str) -> dict[tuple, Path]:
    """(dataset, method, seed) -> directory, for finished runs from a clean tree."""
    runs = {}
    for path in sorted((outputs / stage).glob("*/*/seed*/meta.json")):
        meta = json.loads(path.read_text())
        if meta["status"] == "finished" and not meta["git"]["dirty"]:
            runs[(meta["dataset"], meta["method"], meta["seed"])] = path.parent
    return runs


def accuracy_table(outputs: Path, audit: dict) -> pd.DataFrame:
    """Test accuracy per (dataset, method, subset), pooled over seeds, with a user-bootstrap CI."""
    by_config = {}
    for (dataset, method, _), path in clean_runs(outputs, "train").items():
        by_config.setdefault((dataset, method), []).append(pd.read_parquet(path / "predictions_test.parquet"))
    rows = []
    for (dataset, method), preds in by_config.items():
        for subset, select in SUBSETS.items():
            # pooled over seeds, so the estimate is the mean accuracy; users are the resampled unit
            d = select(pd.concat(preds, ignore_index=True))
            if d.empty:
                continue
            ci = accuracy_bootstrap({"m": d}, lambda a: a["m"], n_boot=audit["n_boot"])
            rows.append({"dataset": dataset, "method": method, "subset": subset, "n_seeds": len(preds),
                         "n_pairs": len(d) // len(preds), "acc": ci["estimate"], "lo": ci["lo"], "hi": ci["hi"]})
    return pd.DataFrame(rows)


def train_accuracy_table(outputs: Path, audit: dict) -> pd.DataFrame:
    """Training and test accuracy per (dataset, method, subset), over the seeds that have both.
    Training predictions come from the train run, else from a later score_train run."""
    scored = clean_runs(outputs, "score_train")
    by_config = {}
    for key, path in clean_runs(outputs, "train").items():
        train_file = path / "predictions_train.parquet"
        if not train_file.exists() and key in scored:
            train_file = scored[key] / "predictions_train.parquet"
        if train_file.exists():
            pair = (pd.read_parquet(train_file), pd.read_parquet(path / "predictions_test.parquet"))
            by_config.setdefault(key[:2], []).append(pair)
    rows = []
    for (dataset, method), pairs in by_config.items():
        for subset, select in SUBSETS.items():
            est = {}
            for i, split in enumerate(("train", "test")):
                d = select(pd.concat([p[i] for p in pairs], ignore_index=True))
                if d.empty:
                    break
                ci = accuracy_bootstrap({"m": d}, lambda a: a["m"], n_boot=audit["n_boot"])
                est.update({f"acc_{split}": ci["estimate"], f"{split}_lo": ci["lo"], f"{split}_hi": ci["hi"]})
            if len(est) == 6:
                rows.append({"dataset": dataset, "method": method, "subset": subset, "n_seeds": len(pairs),
                             **est, "gap": est["acc_train"] - est["acc_test"]})
    return pd.DataFrame(rows)


def gain_table(outputs: Path, audit: dict) -> pd.DataFrame:
    """Each method's gain over shared BT per subset, in accuracy, with a paired user-bootstrap CI.
    On UF-P2, only the disagree subset can show personalization: on agree pairs both types want
    the same answer. Seeds are pooled per method, as in `accuracy_table`."""
    by_config = {}
    for (dataset, method, _), path in clean_runs(outputs, "train").items():
        by_config.setdefault((dataset, method), []).append(pd.read_parquet(path / "predictions_test.parquet"))
    pooled = {k: pd.concat(v, ignore_index=True) for k, v in by_config.items()}
    rows = []
    for (dataset, method), d in pooled.items():
        shared = pooled.get((dataset, "shared_bt"))
        if method == "shared_bt" or shared is None:
            continue
        for subset, select in SUBSETS.items():
            m, s = select(d), select(shared)
            if m.empty:
                continue
            ci = accuracy_bootstrap({"m": m, "s": s}, lambda a: a["m"] - a["s"], n_boot=audit["n_boot"])
            rows.append({"dataset": dataset, "method": method, "subset": subset,
                         "n_seeds": len(by_config[dataset, method]), "n_users": ci["n_users"],
                         "gain": ci["estimate"], "lo": ci["lo"], "hi": ci["hi"]})
    return pd.DataFrame(rows)


def probe_table(outputs: Path, stage: str = "probe", file: str = "probes.csv") -> pd.DataFrame:
    """Probe score, control and selectivity per family (and probe), mean and t-interval over seeds."""
    runs = [pd.read_csv(path / file).assign(dataset=d, method=m)
            for (d, m, _), path in clean_runs(outputs, stage).items() if (path / file).exists()]
    if not runs:
        return pd.DataFrame()
    df = pd.concat(runs)
    keys = ["dataset", "method", "family", *(["probe"] if "probe" in df else [])]
    rows = []
    for values, g in df.groupby(keys):
        n, sel = len(g), g.selectivity.to_numpy()
        half = student_t.ppf(0.975, n - 1) * sel.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rows.append({**dict(zip(keys, values)), "n_seeds": n,
                     "score": g.score.mean(), "control": g.control.mean(),
                     "selectivity": sel.mean(), "lo": sel.mean() - half, "hi": sel.mean() + half})
    return pd.DataFrame(rows)


def gain_share_table(outputs: Path, audit: dict) -> pd.DataFrame:
    """LEACE gain share per family, from erased predictions, with a user-bootstrap CI and the Pets check."""
    trained = clean_runs(outputs, "train")
    by_config = {}
    for (dataset, method, seed), path in clean_runs(outputs, "erase").items():
        full, shared = trained.get((dataset, method, seed)), trained.get((dataset, "shared_bt", seed))
        if full is None or shared is None:
            continue
        for file in path.glob("predictions_erased_*.parquet"):
            family = file.stem.removeprefix("predictions_erased_")
            by_config.setdefault((dataset, method, family), []).append(
                (full / "predictions_test.parquet", file, shared / "predictions_test.parquet"))

    def share(a):
        return gain_share(a["personalized"], a["erased"], a["shared"], audit["min_gain_for_share"])

    rows = []
    for (dataset, method, family), files in by_config.items():
        tables = {name: pd.concat([pd.read_parquet(f[i]) for f in files], ignore_index=True)
                  for i, name in enumerate(("personalized", "erased", "shared"))}
        ci = accuracy_bootstrap(tables, share, n_boot=audit["n_boot"])
        # success criterion 1 applies to Pets only
        checked = dataset == "pets" and np.isfinite(ci["estimate"])
        passes = bool(ci["estimate"] >= 0.8) if checked else None
        rows.append({"dataset": dataset, "method": method, "family": family, "n_seeds": len(files),
                     "gain_share": ci["estimate"], "lo": ci["lo"], "hi": ci["hi"],
                     "residual": 1 - ci["estimate"], "frac_undefined": ci["frac_undefined"],
                     "passes_check": passes})
    return pd.DataFrame(rows)


def flip_arms(files: list[tuple]) -> dict[str, pd.DataFrame]:
    """Both resample arms, relabeled so a row is "correct" when the swap flipped the model's
    preference on that pair (label := the opposite of the user's own prediction). Accuracy
    can stay put when a swap moves predictions to no net benefit; flips show the movement."""
    rows = []
    for own, donor, _ in files:
        p_own = pd.read_parquet(own, columns=["user_id", "pair_id", "p"]).rename(columns={"p": "p_own"})
        d = pd.read_parquet(donor).merge(p_own, on=["user_id", "pair_id"])
        rows.append(d.assign(label=(d.p_own <= 0.5).astype(int)))
    return arms(pd.concat(rows, ignore_index=True))


def full_use_flips(resampled: pd.DataFrame) -> float:
    """Share of resampled (pair, donor) weight a model that reads the type perfectly from the
    history would flip: the types disagree on the pair, the donor has the other type, and the
    user's history determines the type (where both types share a history, a swap changes
    nothing a history reader can see). NaN for families without these columns."""
    cols = {"disagree", "type_known", "user_type", "donor_class"}
    if not cols <= set(resampled):
        return float("nan")
    r = resampled
    flips = r.disagree.astype(bool) & r.type_known.astype(bool) & (r.donor_class != r.user_type)
    return float(np.average(flips, weights=r.weight))


def resample_table(outputs: Path, audit: dict) -> pd.DataFrame:
    """Resample gain share per family, from the control and resampled arms, with the Pets check."""
    trained = clean_runs(outputs, "train")
    by_config = {}
    for (dataset, method, seed), path in clean_runs(outputs, "resample").items():
        full, shared = trained.get((dataset, method, seed)), trained.get((dataset, "shared_bt", seed))
        if full is None or shared is None:
            continue
        for file in path.glob("predictions_resampled_*.parquet"):
            family = file.stem.removeprefix("predictions_resampled_")
            by_config.setdefault((dataset, method, family), []).append(
                (full / "predictions_test.parquet", file, shared / "predictions_test.parquet"))

    rows = []
    for (dataset, method, family), files in by_config.items():
        tables = {name: pd.concat([pd.read_parquet(f[i]) for f in files], ignore_index=True)
                  for i, name in ((0, "personalized"), (2, "shared"))}
        tables.update(arms(pd.concat([pd.read_parquet(f[1]) for f in files], ignore_index=True)))
        ci = accuracy_bootstrap(tables, lambda a: resample_share(a, audit["min_gain_for_share"]),
                                n_boot=audit["n_boot"])
        # Sec. 3.3's headline: defined whatever the gain (same users and resamples as the share)
        change = accuracy_bootstrap(tables, lambda a: a["resampled"] - a["control"], n_boot=audit["n_boot"])
        # flips the family causes, beyond what any swap causes (control arm)
        flips = flip_arms(files)
        flip = accuracy_bootstrap(flips, lambda a: a["resampled"] - a["control"], n_boot=audit["n_boot"])
        checked = dataset == "pets" and np.isfinite(ci["estimate"])
        rows.append({"dataset": dataset, "method": method, "family": family, "n_seeds": len(files),
                     "n_users": ci["n_users"],  # users with donors; the rest are left out
                     "acc_control": weighted_accuracy(tables["control"]),
                     "acc_resampled": weighted_accuracy(tables["resampled"]),
                     "change": change["estimate"], "change_lo": change["lo"], "change_hi": change["hi"],
                     "flip_control": weighted_accuracy(flips["control"]),
                     "flip_resampled": weighted_accuracy(flips["resampled"]),
                     "flip_change": flip["estimate"], "flip_lo": flip["lo"], "flip_hi": flip["hi"],
                     "flip_full_use": full_use_flips(tables["resampled"]) if family == "type" else np.nan,
                     "gain_share": ci["estimate"], "lo": ci["lo"], "hi": ci["hi"],
                     "frac_undefined": ci["frac_undefined"],
                     "passes_check": bool(ci["estimate"] >= 0.8) if checked else None})
    return pd.DataFrame(rows)


def residual_table(outputs: Path, audit: dict) -> pd.DataFrame:
    """The gain no family explains: (Acc(z) - Acc(lookalike)) / gain, user-bootstrap CI."""
    trained = clean_runs(outputs, "train")
    by_config = {}
    for (dataset, method, seed), path in clean_runs(outputs, "resample").items():
        full, shared = trained.get((dataset, method, seed)), trained.get((dataset, "shared_bt", seed))
        if full is None or shared is None or not (path / "predictions_lookalike.parquet").exists():
            continue
        by_config.setdefault((dataset, method), []).append(
            (full / "predictions_test.parquet", path / "predictions_lookalike.parquet",
             shared / "predictions_test.parquet"))

    def share(a):
        return gain_share(a["personalized"], a["lookalike"], a["shared"], audit["min_gain_for_share"])

    rows = []
    for (dataset, method), files in by_config.items():
        tables = {name: pd.concat([pd.read_parquet(f[i]) for f in files], ignore_index=True)
                  for i, name in enumerate(("personalized", "lookalike", "shared"))}
        ci = accuracy_bootstrap(tables, share, n_boot=audit["n_boot"])
        change = accuracy_bootstrap(tables, lambda a: a["lookalike"] - a["personalized"], n_boot=audit["n_boot"])
        rows.append({"dataset": dataset, "method": method, "n_seeds": len(files),
                     "n_users": ci["n_users"],  # users with a lookalike; the rest are left out
                     "acc_lookalike": weighted_accuracy(tables["lookalike"]),
                     "change": change["estimate"], "change_lo": change["lo"], "change_hi": change["hi"],
                     "residual": ci["estimate"], "lo": ci["lo"], "hi": ci["hi"],
                     "frac_undefined": ci["frac_undefined"]})
    return pd.DataFrame(rows)


def reference_table(outputs: Path, processed: Path, audit: dict) -> pd.DataFrame:
    """Score the summarizer's direct answers about each UF-P2 user's type (raw-history reference)."""
    path = clean_runs(outputs, "summarize").get(("uf_p2", "plus_untrained", 0))
    if path is None:
        return pd.DataFrame()
    with open(path / "generations.jsonl", encoding="utf-8") as f:
        answers = {r["id"]: r["text"].lower() for r in map(json.loads, f) if r["task"] == "type"}
    df = pd.read_parquet(processed / "uf_p2/examples.parquet")
    users = df[df.split == "test"].drop_duplicates("user_id")

    def parse(text):
        said = [t for t in ("helpfulness", "honesty") if t in text]
        return said[0] if len(said) == 1 else "unclear"  # unclear answers count as wrong

    rows = []
    for subset, d in (("all", users), ("type_known", users[users.type_known])):
        y, pred = d.user_type.to_numpy(str), np.array([parse(answers[h]) for h in d.history_id])

        def score(idx, y=y, pred=pred):
            return np.mean([np.mean(pred[idx][y[idx] == c] == c) for c in np.unique(y[idx])])

        rng = np.random.default_rng(0)
        boots = [score(rng.integers(0, len(y), len(y))) for _ in range(audit["n_boot"])]
        lo, hi = np.quantile(boots, [0.025, 0.975])
        rows.append({"dataset": "uf_p2", "family": "type", "subset": subset, "n_users": len(y),
                     "score": score(np.arange(len(y))), "lo": lo, "hi": hi,
                     "frac_unclear": np.mean(pred == "unclear")})
    return pd.DataFrame(rows)


def main(outputs: Path, results: Path, processed: Path, audit: dict) -> None:
    """Build every table from the finished runs in `outputs` and write the non-empty ones to `results`."""
    tables = {
        "accuracy": accuracy_table(outputs, audit),
        "train_accuracy": train_accuracy_table(outputs, audit),
        "gains": gain_table(outputs, audit),
        "probes": probe_table(outputs),
        "probes_erased": probe_table(outputs, "erase", "probes_erased.csv"),
        "gain_shares": gain_share_table(outputs, audit),
        "resample_shares": resample_table(outputs, audit),
        "residual": residual_table(outputs, audit),
        "raw_history_reference": reference_table(outputs, processed, audit),
    }
    results.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if table.empty:
            print(f"[zaudit] {name}: no finished runs yet")
            continue
        table.to_csv(results / f"{name}.csv", index=False)
        print(f"[zaudit] wrote {results / name}.csv\n{table.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main(OUTPUT_ROOT, REPO_ROOT / "results", REPO_ROOT / "data/processed",
         load_config(CONFIG_ROOT / "base.yaml")["audit"])

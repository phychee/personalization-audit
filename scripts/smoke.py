"""End-to-end audit on the synthetic world (CPU, ~1 min). Run: `make smoke`.

Exercises the exact code paths the real audit uses (probes, LEACE, resample ablation, gain
share, user bootstrap, run bookkeeping) on a world where the right answer is known. If this prints
FAIL, fix the audit code before spending GPU hours.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from zaudit.config import load_config
from zaudit.erasure import erase, fit_eraser, gain_share
from zaudit.probes import probe_score
from zaudit.resample import arms, donors, lookalikes, resample_share
from zaudit.run import start_run
from zaudit.stats import accuracy_bootstrap, pair_accuracy, paired_user_bootstrap
from zaudit.synthetic import fit_models, make_world, predict


def main(cfg: dict) -> None:
    """Run the whole audit on the synthetic world and print PASS / FAIL for each known answer."""
    run = start_run("smoke", cfg)
    seed = cfg["seed"]
    world = make_world(**cfg["world"], seed=seed)
    users, z, pairs = world["users"], world["z"], world["pairs"]

    # Split BY USER: probes, erasers, and models never see test users.
    rng = np.random.default_rng(seed)
    test_users = set(rng.choice(users.user_id, size=len(users) // 2, replace=False).tolist())
    is_test = users.user_id.isin(test_users).to_numpy()
    tr_pairs, te_pairs = pairs[~pairs.user_id.isin(test_users)], pairs[pairs.user_id.isin(test_users)]

    models = fit_models(tr_pairs, z, seed=seed)
    preds = {"shared": predict(models, "shared", te_pairs, z),
             "personalized": predict(models, "personalized", te_pairs, z)}

    probe_rows, gs_rows = [], []
    for family in cfg["families"]:
        y = users[family].to_numpy()
        # What does z encode? (paper Sec. 3.2)
        pr = probe_score(z[~is_test], y[~is_test], z[is_test], y[is_test], kind="categorical", seed=seed)
        probe_rows.append({"family": family, **pr})

        # What does the reward model use? (paper Sec. 3.3) First by erasure.
        # Eraser fit on train users, applied to all.
        eraser = fit_eraser(z[~is_test], y[~is_test], kind="categorical")
        preds[f"erased_{family}"] = predict(models, "personalized", te_pairs, erase(eraser, z))

        def gs(d, fam=family):
            return gain_share(pair_accuracy(d["personalized"]), pair_accuracy(d[f"erased_{fam}"]),
                              pair_accuracy(d["shared"]))

        ci = paired_user_bootstrap({k: preds[k] for k in ("personalized", "shared", f"erased_{family}")},
                                   gs, n_boot=cfg["n_boot"], seed=seed)
        # The same question by resample ablation: donors share every other family
        others = [f for f in cfg["families"] if f != family]
        table = donors(users[is_test], family, others, n_donors=5, seed=seed)
        rows = te_pairs.merge(table, on="user_id")
        p = predict(models, "personalized", rows.assign(user_id=rows.donor_id), z).p.to_numpy()
        tables = {"personalized": preds["personalized"], "shared": preds["shared"],
                  **arms(rows.assign(p=p))}
        rs = accuracy_bootstrap(tables, resample_share, n_boot=cfg["n_boot"], seed=seed)
        gs_rows.append({"family": family, "acc_erased": pair_accuracy(preds[f"erased_{family}"]),
                        "gain_share": ci["estimate"], "gs_lo": ci["lo"], "gs_hi": ci["hi"],
                        "resample_share": rs["estimate"], "rs_lo": rs["lo"], "rs_hi": rs["hi"]})

    # Residual: lookalikes match on the named families. Naming every family leaves ~0;
    # leaving out type (the one the model uses) leaves ~all of the gain unexplained.
    residual = {}
    for named in (cfg["families"], ["region"]):
        specs = {f: {"kind": "categorical", "column": f} for f in named}
        rows = te_pairs.merge(lookalikes(users[is_test], specs, n_donors=5, seed=seed), on="user_id")
        p = predict(models, "personalized", rows.assign(user_id=rows.donor_id), z).p.to_numpy()
        tables = {"personalized": preds["personalized"], "shared": preds["shared"], "lookalike": rows.assign(p=p)}
        residual["+".join(named)] = accuracy_bootstrap(
            tables, lambda a: gain_share(a["personalized"], a["lookalike"], a["shared"]),
            n_boot=cfg["n_boot"], seed=seed)["estimate"]
    print("residual by named families:", {k: round(v, 3) for k, v in residual.items()})

    for name, df in preds.items():
        df.to_parquet(run.path(f"predictions_{name}.parquet"))
    probes, shares = pd.DataFrame(probe_rows), pd.DataFrame(gs_rows)
    probes.to_csv(run.path("probes.csv"), index=False)
    shares.to_csv(run.path("gain_shares.csv"), index=False)

    acc = {k: pair_accuracy(preds[k]) for k in ("shared", "personalized")}
    print(f"\nacc shared={acc['shared']:.3f}  personalized={acc['personalized']:.3f}")
    print(probes.round(3).to_string(index=False))
    print(shares.round(3).to_string(index=False))

    # The known answers. Same bar as the Pets check (paper Sec. 4.2): >= 80% of gain removed.
    s = shares.set_index("family")
    checks = {
        "personalization helps": acc["personalized"] - acc["shared"] > 0.2,
        "probe decodes type": probes.set_index("family").loc["type", "selectivity"] > 0.3,
        "erasing type removes >=80% of gain": s.loc["type", "gain_share"] >= 0.8,
        "erasing region removes <20% of gain": abs(s.loc["region", "gain_share"]) < 0.2,
        "resampling type removes >=80% of gain": s.loc["type", "resample_share"] >= 0.8,
        "resampling region removes <20% of gain": abs(s.loc["region", "resample_share"]) < 0.2,
        "lookalikes on every family leave <20% residual": abs(residual["type+region"]) < 0.2,
        "lookalikes without type leave >=80% residual": residual["region"] >= 0.8,
    }
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    run.finish({**{f"acc_{k}": v for k, v in acc.items()},
                **{f"gs_{f}": s.loc[f, "gain_share"] for f in s.index},
                "all_checks_pass": all(checks.values())})
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp/smoke.yaml")
    ap.add_argument("overrides", nargs="*", help="key=value, e.g. seed=1 world.n_users=200")
    args = ap.parse_args()
    main(load_config(args.config, args.overrides))

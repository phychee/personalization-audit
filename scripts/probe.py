"""probe ("What does z encode?", paper Sec. 3.2): linear probes from z to each attribute family.

Reads:   outputs/extract_z/<dataset>/<method>/seed<k>/{z.npy, users.parquet}
Writes:  outputs/probe/<dataset>/<method>/seed<k>/probes.csv
           family, kind, score, control, selectivity
"""
import numpy as np
import pandas as pd

from zaudit.cli import stage_config
from zaudit.pipeline import family_labels
from zaudit.probes import probe_score
from zaudit.run import run_dir, start_run


def main(cfg: dict) -> None:
    """Fit a probe from z to each attribute family on probe-train users; score on probe-test users."""
    src = run_dir("extract_z", cfg["dataset"]["name"], cfg["method"]["name"], cfg["seed"])
    z, users = np.load(src / "z.npy"), pd.read_parquet(src / "users.parquet")
    run = start_run("probe", cfg)
    rows = []
    for family, spec in cfg["dataset"]["families"].items():
        y, known = family_labels(users, spec)
        tr, te = known & (users["split"] == "probe_train").to_numpy(), known & (users["split"] == "probe_test").to_numpy()
        res = probe_score(z[tr], y[tr], z[te], y[te], kind=spec["kind"],
                          n_control=cfg["audit"]["probe_n_control"], seed=cfg["seed"])
        rows.append({"family": family, "kind": spec["kind"], **res})
        run.log({f"probe/{family}/selectivity": res["selectivity"]})
    df = pd.DataFrame(rows)
    df.to_csv(run.path("probes.csv"), index=False)
    run.finish({f"sel_{r.family}": r.selectivity for r in df.itertuples()})


if __name__ == "__main__":
    main(stage_config(__doc__.splitlines()[0]))

"""Summarize measured trials with separate optima for gate count and estimated success."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(group, seeds=20):
    plain = group[group["mode"] == "plain"]
    special = group[group["mode"] == "special"]
    trial = group[~group["mode"].isin(["plain", "special"])].set_index("mode")
    if (sorted(plain.seed) != list(range(seeds)) or trial.seconds.nunique() != 1
            or trial.index.has_duplicates or "o3" not in trial.index):
        raise ValueError("Missing or repeated runs")
    row = dict(budget=plain.seconds.sum(), elapsed=trial.seconds.iloc[0],
               o3=plain.n_2q.min(), selected=trial.n_2q.min(),
               log_o3=plain.log_esp.max(), log_selected=trial.log_esp.max(),
               best_esp=trial.log_esp.idxmax(), best_count=trial.n_2q.idxmin(),
               min_depth=trial.depth.min(), o3_min_depth=plain.depth.min())
    for method in ["edges", "readout", "rewrite"]:
        if method in trial.index:
            row["log_" + method] = trial.loc[method, "log_esp"]
    if "readout" in trial.index and "edges" not in trial.index:
        row["log_edges"] = row["log_readout"]  # identical layout, compiled once
    if len(special) or group.family.iloc[0] in ("qft", "qftentangled", "vqe_two_local"):
        if sorted(special.seed) != list(range(seeds)):
            raise ValueError("Incomplete specialist")
        row.update(special=special.n_2q.min(), log_special=special.log_esp.max(),
                   special_time=special.seconds.sum())
    return row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    df = pd.read_csv(args.folder / "runs.csv")
    keys = ["device", "circuit", "family", "size_qubits"]
    rows = [dict(zip(keys, key), **summarize(group, args.seeds)) for key, group in df.groupby(keys)]
    table = pd.DataFrame(rows)
    table["fits"] = table.elapsed <= table.budget
    table.to_csv(args.folder / "summary.csv", index=False)
    for name, g in table.groupby("family"):
        finite = np.isfinite(g.log_selected) & np.isfinite(g.log_o3)
        print(name, len(g), "fit", g.fits.sum(), "count ratio", np.exp(np.log(g.selected / g.o3).mean()),
              "finite ESP pairs", finite.sum(), "log ESP delta",
              (g.loc[finite, "log_selected"] - g.loc[finite, "log_o3"]).mean() if finite.any() else "n/a")


if __name__ == "__main__":
    main()

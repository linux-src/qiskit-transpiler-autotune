"""Reanalyse archived SABRE and hardware runs without compiling or submitting jobs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from qta.sabre_modes_report import BUDGETS, STRATEGIES, compare, summary

PORTFOLIO = "absorb+commute_absorb"


def clustered(frame, unit):
    """Resample whole clusters, preserving the original row-weighted estimand."""
    groups = frame.groupby(unit).log_ratio.agg(["sum", "size"])
    indices = np.random.default_rng(42).integers(len(groups), size=(10000, len(groups)))
    means = groups["sum"].to_numpy()[indices].sum(1) / groups["size"].to_numpy()[indices].sum(1)
    low, high = np.exp(np.quantile(means, [.025, .975]))
    omitted = (frame.log_ratio.sum() - groups["sum"]) / (len(frame) - groups["size"])
    return dict(unit=unit, clusters=len(groups), ratio=np.exp(frame.log_ratio.mean()),
                low=low, high=high, equal_weight=np.exp(groups["sum"].div(groups["size"]).mean()),
                worst_leave_one_out=np.exp(omitted.max()))


def audit_suite(root, out, suite):
    runs = {mode: pd.read_csv(root / mode / "runs.csv")
            for mode in ("off", "commute", "absorb", "commute_absorb")}
    keys = ["device", "circuit", "num_qubits", "seed"]
    for mode, df in runs.items():
        values = df[["time_s", "n_2q"]]
        if (df.log_esp.isna().any() or (df.log_esp > 0).any() or df.duplicated(keys).any() or not np.isfinite(values).all().all()
                or (df.time_s <= 0).any() or (df.n_2q <= 0).any()
                or not df.groupby(keys[:-1]).seed.apply(lambda s: sorted(s) == list(range(20))).all()
                or not df[keys].sort_values(keys).reset_index(drop=True).equals(
                    runs["off"][keys].sort_values(keys).reset_index(drop=True))):
            raise ValueError(f"Invalid or unmatched runs in {suite}/{mode}")
    checks, budgets = [], []
    first = runs["absorb"].query("seed == 0").set_index(keys[:-1]).time_s
    for k in BUDGETS:
        table = compare(runs, STRATEGIES, k)
        checks.extend(summary(table, STRATEGIES, k))
        limit = runs["off"].query("seed < @k").groupby(keys[:-1]).time_s.sum()
        over = first.gt(limit).reindex(table.set_index(keys[:-1]).index).to_numpy()
        table["log_ratio"] = np.log(table[PORTFOLIO + "_n"] / table.plain_n)
        budgets.append(dict(suite=suite, k=k, over=int(over.sum()), total=len(table),
                            ratio_if_fit=np.exp(table.loc[~over, "log_ratio"].mean())))
    pd.testing.assert_frame_equal(pd.DataFrame(checks), pd.read_csv(root / "report/summary.csv"))
    table.to_csv(out / f"{suite}.csv", index=False)
    return budgets, [dict(suite=suite, **clustered(table, unit)) for unit in ("circuit", "family")]


def hardware(root, out):
    runs = pd.read_csv(root / "off/runs.csv")
    rejected = set(runs.groupby("circuit").log_esp.max().loc[lambda s: s < np.log(.3)].index)
    excluded = set(pd.read_csv(root / "excluded.csv").circuit)
    pairs = pd.read_csv(root / "paired.csv")
    if (rejected & excluded or set(runs.circuit) - rejected - excluded != set(pairs.circuit)
            or pairs.duplicated(["circuit", "instance"]).any()
            or not pairs.groupby("circuit").size().eq(3).all()):
        raise ValueError("Hardware selection does not reconcile")
    pd.Series(sorted(rejected), name="circuit").to_csv(out / "below_esp.csv", index=False)
    pairs["delta"] = pairs.fidelity_portfolio - pairs.fidelity_plain
    np.testing.assert_allclose(pairs.gain, pairs.delta / pairs.fidelity_plain, atol=1e-12)
    same = pairs.qubits_plain == pairs.qubits_portfolio
    rows = []
    for label, frame in [("all", pairs), ("same", pairs[same]),
                         ("complete", pairs[~pairs.circuit.isin(pairs.loc[~same, "circuit"])])]:
        by = frame.groupby("circuit")[["gain", "delta"]].mean()
        if label == "all":
            by.to_csv(out / "hardware.csv")
        low, high = np.quantile(np.random.default_rng(42).choice(
            by.delta.to_numpy(), size=(10000, len(by))).mean(1), [.025, .975])
        rows.append(dict(sample=label, pairs=len(frame), circuits=len(by), wins=(by.gain > 0).sum(),
                         mean=by.gain.mean(), median=by.gain.median(), delta=by.delta.mean(),
                         low=low, high=high, p=wilcoxon(by.gain).pvalue))
    pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    budgets, clusters = [], []
    for suite, folder in [("main", "sabre_absorb"), ("holdout", "sabre_absorb_holdout")]:
        b, c = audit_suite(args.data / folder, args.out, suite)
        budgets.extend(b)
        clusters.extend(c)
    for name, rows in [("budgets", budgets), ("clusters", clusters)]:
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False)
    hardware(args.data / "hardware/marrakesh_same_region", args.out)


if __name__ == "__main__":
    main()

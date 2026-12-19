"""Replay online mode choices using only completed trials for each decision."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qta.validation import clustered

MODES = ("absorb", "commute_absorb", "off")
KEYS = ["device", "circuit"]


def replay(streams, budget, period, probe):
    """Probe each eligible mode, then exploit the incumbent with periodic exploration."""
    count = [0] * len(streams)
    best = [float("inf")] * len(streams)
    spent = 0.
    for step in range(sum(map(len, streams))):
        available = [i for i in range(len(streams)) if count[i] < len(streams[i])]
        if step < probe * len(streams) or step % period == 0:
            i = min(available, key=lambda j: (count[j], j))
        else:
            i = min(available, key=lambda j: (best[j], count[j], j))
        seconds, gates = streams[i][count[i]]
        if spent + seconds > budget:
            break
        count[i] += 1
        best[i] = min(best[i], gates)
        spent += seconds
    if sum(count) == 0:
        raise ValueError("No complete attempt fits")
    return min(best), spent


def load(root):
    modes = []
    for mode in MODES:
        df = pd.read_csv(root / mode / "runs.csv").sort_values("seed")
        modes.append({key: list(zip(g.time_s, g.n_2q)) for key, g in df.groupby(KEYS)})
    return {key: [mode[key] for mode in modes] for key in modes[0]}


def evaluate(streams, arms, period, probe):
    rows = []
    for (device, circuit), runs in streams.items():
        budget = sum(t for t, _ in runs[-1])
        plain = min(g for _, g in runs[-1])
        fixed, _ = replay(runs[:2], budget, 1, 1)
        gates, spent = replay(runs[:arms], budget, period, probe)
        rows.append(dict(device=device, circuit=circuit, family=circuit.rsplit("_", 1)[0],
                         plain=plain, fixed=fixed, adaptive=gates, spent=spent, budget=budget,
                         log_ratio=np.log(gates / fixed)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    main = load(args.data / "sabre_absorb")
    scores = []
    for arms in (2, 3):
        for period in (2, 3, 5, 10):
            for probe in (1, 2, 3):
                table = evaluate(main, arms, period, probe)
                scores.append(dict(arms=arms, period=period, probe=probe, ratio=np.exp(table.log_ratio.mean())))
    pd.DataFrame(scores).to_csv(args.out / "search.csv", index=False)
    winner = min(scores, key=lambda r: r["ratio"])
    print(winner)
    for name, streams in [("main", main), ("holdout", load(args.data / "sabre_absorb_holdout"))]:
        table = evaluate(streams, winner["arms"], winner["period"], winner["probe"])
        table.to_csv(args.out / f"{name}.csv", index=False)
        print(name, clustered(table, "family"), np.exp(np.log(table.adaptive / table.plain).mean()))


if __name__ == "__main__":
    main()

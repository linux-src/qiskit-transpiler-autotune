"""Run calibrated path placement against saved local O3 trials and archived H16 results."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd

from qta.circuits import get_device, load_suite
from qta.metrics import measure
from qta.path_layout import compile_line
from qta.runner import write_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    trials = pd.concat([pd.read_csv(args.data / name / "runs.csv")
                        for name in ("rewrite_fourier", "rewrite_vqe")])
    history = pd.read_csv(args.data / "sabre_absorb/report/per_circuit_k20.csv")
    keys = ["device", "circuit"]
    history = history.set_index(keys)
    rows = []
    for device, frame in trials.groupby("device"):
        backend = get_device(device)
        for cid, group in frame.groupby("circuit"):
            family, size = cid.rsplit("_", 1)
            qc = load_suite(args.data / "circuits", [(family, int(size))])[cid]
            baseline = group.query("strategy == 'o3'")
            if sorted(baseline.seed) != list(range(20)):
                raise ValueError(f"Incomplete baseline for {device}/{cid}")
            start = perf_counter()
            result = compile_line(qc, backend)
            seconds = perf_counter() - start
            metrics = measure(result, backend.target)
            best = baseline.sort_values(["n_2q", "depth", "seed"]).iloc[0]
            prev = history.loc[(device, cid)]
            rows.append(dict(device=device, circuit=cid, family=family, qubits=int(size),
                             o3=best.n_2q, o3_depth=best.depth, o3_best_log_esp=baseline.log_esp.max(),
                             budget=baseline.time_s.sum(), h16=prev["absorb+commute_absorb_n"],
                             unplaced=group.query("strategy == 'rewrite'").n_2q.item(),
                             time_s=seconds, **metrics.as_dict()))
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "comparison.csv", index=False)
    print(table[["device", "circuit", "o3", "h16", "unplaced", "n_2q"]].to_string(index=False))
    write_environment(args.out, experiment="line_bench", args=vars(args))


if __name__ == "__main__":
    main()

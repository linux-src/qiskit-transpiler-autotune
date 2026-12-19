"""Measure tree-preparation cost independently of the archived default trials."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import pandas as pd

from qta.circuits import get_device, load_suite
from qta.ghz import prepare_ghz
from qta.runner import write_environment
from qta.selector import compile_ghz


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("wide", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--slack", type=float, default=0.)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    circuits = load_suite(args.wide / "circuits", [("ghz", n) for n in (64, 80, 100, 127, 156)])
    runs = pd.read_csv(args.wide / "runs.csv")
    backend = get_device("fez")
    rows = []
    for cid, source in circuits.items():
        plain = runs[(runs.device == "fez") & (runs.circuit == cid) & (runs["mode"] == "plain")]
        start = perf_counter()
        result = compile_ghz(source, backend, slack=args.slack)
        seconds = perf_counter() - start
        tree, layout = prepare_ghz(source, backend.target, slack=args.slack)
        if tree.count_ops()["cx"] != source.num_qubits - 1:
            raise ValueError("Unexpected tree size")
        row = dict(circuit=cid, seconds=seconds, path=" ".join(map(str, layout)), **result.metrics.as_dict())
        if sorted(plain.seed) == list(range(20)):
            row.update(plain_n=plain.n_2q.min(), plain_depth=plain.depth.min(),
                       plain_depth_2q=plain.depth_2q.min(), plain_log=plain.log_esp.max(),
                       budget=plain.seconds.sum())
        rows.append(row)
        print(cid, seconds, result.metrics, flush=True)
        pd.DataFrame(rows).to_csv(args.out / "tree.csv", index=False)
    write_environment(args.out, experiment="ghz_bench", args=vars(args))


if __name__ == "__main__":
    main()

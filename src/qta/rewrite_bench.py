"""Measure CX compression vs O3, including the cost of rewriting once per circuit."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
from qiskit.transpiler import generate_preset_pass_manager

from qta.circuits import DATASET, get_device, load_suite
from qta.metrics import measure
from qta.rewrite import optimize
from qta.runner import write_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--circuits-dir", type=Path, required=True)
    parser.add_argument("--families", nargs="+", default=["vqe_two_local"])
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--zero-input", action="store_true")
    parser.add_argument("--complete-only", action="store_true")
    parser.add_argument("--devices", nargs="+", default=["torino", "sherbrooke"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    circuits = load_suite(args.circuits_dir, [x for x in DATASET if x[0] in args.families])
    rows = []
    for device in args.devices:
        backend = get_device(device)
        for cid, source in circuits.items():
            for strategy in ("o3", "rewrite"):
                start = perf_counter()
                qc = optimize(source, zero_input=args.zero_input, complete_only=args.complete_only) if strategy == "rewrite" else source
                prep = perf_counter() - start
                for seed in range(args.seeds if strategy == "o3" else 1):
                    start = perf_counter()
                    result = generate_preset_pass_manager(3, backend=backend, seed_transpiler=seed).run(qc)
                    seconds = perf_counter() - start + prep
                    prep = 0
                    rows.append(dict(device=device, circuit=cid, strategy=strategy, seed=seed,
                                     time_s=seconds, **measure(result, backend.target).as_dict()))
            print(device, cid, flush=True)
            pd.DataFrame(rows).to_csv(args.out / "runs.csv", index=False)
    write_environment(args.out, experiment="rewrite", args=vars(args))


if __name__ == "__main__":
    main()

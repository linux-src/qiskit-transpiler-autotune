"""Out-of-size test of the line compiler. Run alone on the same host as O3."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import pandas as pd
from qiskit.transpiler import generate_preset_pass_manager

from qta.circuits import load_suite, get_device
from qta.metrics import measure
from qta.path_layout import compile_line
from qta.runner import write_environment


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="fez")
    parser.add_argument("--sizes", type=int, nargs="+", default=[44, 48])
    args = parser.parse_args()
    suite = [(family, n) for n in args.sizes for family in ("qft", "qftentangled", "vqe_two_local")]
    circuits = load_suite(args.out / "circuits", suite)
    backend = get_device(args.device)
    rows = []
    for cid, source in circuits.items():
        for seed in range(21):
            start = perf_counter()
            if seed < 20:
                result = generate_preset_pass_manager(3, backend=backend, seed_transpiler=seed).run(source)
            else:
                result = compile_line(source, backend)
            seconds = perf_counter() - start
            rows.append(dict(device=args.device, circuit=cid, strategy="o3" if seed < 20 else "line",
                             seed=seed % 20, time_s=seconds, **measure(result, backend.target).as_dict()))
        pd.DataFrame(rows).to_csv(args.out / "runs.csv", index=False)
        print(cid, min(r["n_2q"] for r in rows[-21:-1]), rows[-1]["n_2q"], flush=True)
    write_environment(args.out, experiment="line_transfer", args=vars(args))


if __name__ == "__main__":
    main()

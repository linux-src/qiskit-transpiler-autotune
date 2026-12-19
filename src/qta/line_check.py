"""Numerically verify small cached inputs, including phases and classical wire order."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit.quantum_info import Operator, hellinger_fidelity

from qta.circuits import load_suite, get_device
from qta.commute_equivalence import output_distribution
from qta.esp_check import ideal_distribution
from qta.path_layout import compile_line
from qta.rewrite import optimize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    suite = [(f, n) for f in ("qft", "qftentangled", "vqe_two_local") for n in (6, 8, 10)]
    devices = {d: get_device(d) for d in ("torino", "sherbrooke", "fez")}
    rows = []
    for cid, source in load_suite(args.data / "circuits", suite).items():
        ideal = ideal_distribution(source)
        original = Operator(source.remove_final_measurements(inplace=False))
        reduced = Operator(optimize(source).remove_final_measurements(inplace=False))
        error = np.max(np.abs(original.data - reduced.data))
        for device, backend in devices.items():
            output = compile_line(source, backend)
            fidelity = hellinger_fidelity(ideal, output_distribution(output))
            if not (error < 1e-10 and abs(1 - fidelity) < 1e-9):
                raise ValueError(f"{device}/{cid}: {error=}, {fidelity=}")
            rows.append(dict(device=device, circuit=cid, max_error=error, fidelity=fidelity))
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(args.out / "equivalence.csv", index=False)


if __name__ == "__main__":
    main()

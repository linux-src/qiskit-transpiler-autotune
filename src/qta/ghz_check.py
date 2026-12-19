"""Verify all GHZ stabilizer generators on the actual compiled Fez circuits."""

from argparse import ArgumentParser
from math import isclose
from pathlib import Path

import pandas as pd

from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Pauli, StabilizerState, Statevector

from qta.circuits import load_suite, get_device
from qta.selector import compile_ghz


def check(qc, n):
    physical = [qc.find_bit(inst.qubits[0]).index for inst in qc.data if inst.name == "measure"]
    if len(set(physical)) != n or len(physical) != n:
        raise ValueError("Missing or repeated measurement")
    unitary = qc.remove_final_measurements(inplace=False)
    try:
        state = StabilizerState(unitary)
    except QiskitError:
        # Some targets synthesize a Clifford with non-Clifford rotations.
        if qc.num_qubits > 12:
            raise
        state = Statevector(unitary)

    def expectation(indices, axis):
        label = ["I"] * qc.num_qubits
        for bit in indices:
            label[qc.num_qubits - 1 - bit] = axis
        return float(state.expectation_value(Pauli("".join(label))).real)

    x = expectation(physical, "X")
    zz = min(expectation(pair, "Z") for pair in zip(physical, physical[1:]))
    if not (isclose(x, 1., rel_tol=1e-10) and isclose(zz, 1., rel_tol=1e-10)):
        raise ValueError(f"GHZ stabilizer check failed: {x}, {zz}")
    return x, zz


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("wide", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    b = get_device("fez")
    rows = []
    for n in (64, 80, 100, 127, 156):
        q = load_suite(args.wide / "circuits", [("ghz", n)])[f"ghz_{n}"]
        for slack in (0., .25):
            compiled = compile_ghz(q, b, slack=slack)
            x, zz = check(compiled.circuit, n)
            rows.append(dict(n=n, slack=slack, global_x=x, min_zz=zz, **compiled.metrics.as_dict()))
    pd.DataFrame(rows).to_csv(args.out / "stabilizers.csv", index=False)


if __name__ == "__main__":
    main()

"""Measure the selector, O3 and family-specific Qiskit controls on one host."""

import csv
from argparse import ArgumentParser
from math import isclose, pi
from pathlib import Path
from time import perf_counter

from qiskit import QuantumCircuit
from qiskit.synthesis import synth_qft_line
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import CollectLinearFunctions, HighLevelSynthesis

from qta.circuits import get_device, load_suite
from qta.runner import write_environment
from qta.selector import candidates, compile_candidate


def specialist(qc, family):
    """Only for the cached measured benchmarks with their original bit order."""
    if family == "vqe_two_local":
        return PassManager([CollectLinearFunctions(), HighLevelSynthesis()]).run(qc)
    if family not in ("qft", "qftentangled"):
        raise ValueError(family)
    n = qc.num_qubits
    # MQT reverses measurement destinations, so use a QFT with reversal.
    out = QuantumCircuit(n)
    prefix = n if family == "qftentangled" else 0
    for gate in qc.data[:prefix]:
        out.append(gate.operation, [qc.find_bit(q).index for q in gate.qubits])
    phases, seen, measurements = set(), [], []
    for gate in qc.data[prefix:]:
        bits = [qc.find_bit(q).index for q in gate.qubits]
        if gate.name == "cp":
            a, b = bits
            if (a not in seen or b in seen or a <= b or (a, b) in phases
                    or not isclose(gate.operation.params[0], pi / 2 ** (a - b), rel_tol=1e-12)):
                raise ValueError("Unexpected Fourier phase")
            phases.add((a, b))
        elif gate.name == "h":
            seen.extend(bits)
        elif gate.name == "measure":
            measurements.append((bits[0], qc.find_bit(gate.clbits[0]).index))
        elif gate.name != "barrier":
            raise ValueError(gate.name)
    span = max(a - b for a, b in phases)
    if (seen != list(reversed(range(n))) or sorted(measurements) != [(i, n - 1 - i) for i in range(n)]
            or phases != {(a, b) for a in range(n) for b in range(max(0, a - span), a)}):
        raise ValueError("Unexpected Fourier network")
    out.compose(synth_qft_line(n, do_swaps=True, approximation_degree=n - 1 - span), inplace=True)
    out.measure_all()
    return out


def run_case(qc, backend, family, seeds):
    for mode in ["plain", "special"]:
        if mode == "special" and family not in ("qft", "qftentangled", "vqe_two_local"):
            continue
        start = perf_counter()
        source = qc if mode == "plain" else specialist(qc, family)
        for seed in range(seeds):
            result = compile_candidate(source, backend, seed, mode)
            yield dict(mode=mode, seed=seed, seconds=perf_counter() - start, **result.metrics.as_dict())
            start = perf_counter()
    start = perf_counter()
    selected = list(candidates(qc, backend))
    seconds = perf_counter() - start
    for result in selected:
        yield dict(mode=result.method, seed=0, seconds=seconds, **result.metrics.as_dict())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--devices", nargs="+", default=["torino", "sherbrooke", "fez"])
    parser.add_argument("--families", nargs="+", default=["vqe_two_local", "qft", "qftentangled", "qnn", "vqe_su2"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[6, 8, 16])
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    path = args.out / "runs.csv"
    if path.exists():
        raise FileExistsError(f"Choose a fresh output directory instead of {args.out}")
    args.out.mkdir(exist_ok=True, parents=True)
    suite = [(f, n) for f in args.families for n in args.sizes]
    circuits = load_suite((args.out if args.fresh else args.data) / "circuits", suite)
    write_environment(args.out, experiment="selector_bench", args=vars(args))
    for device in args.devices:
        backend = get_device(device)
        for cid, source in circuits.items():
            family, size = cid.rsplit("_", 1)
            records = run_case(source, backend, family, args.seeds)
            for r in records:
                row = dict(device=device, circuit=cid, family=family, size_qubits=int(size), **r)
                with path.open("a", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    if stream.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)
            print(device, cid, flush=True)


if __name__ == "__main__":
    main()

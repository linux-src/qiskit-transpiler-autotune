"""Estimate transverse-field Ising energy on fixed TwoLocal states under Aer noise."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from qta.circuits import get_device, load_suite
from qta.esp_check import ideal_distribution
from qta.readout import assignment, pauli_mean
from qta.runner import write_environment
from qta.selector import candidates, compile_candidate, rank
from qta.selector_bench import specialist


def energy_component(distribution, basis):
    """Energy per site of -sum ZZ -sum X on an open chain, in the specified basis."""
    total = 0.
    for bits, weight in distribution.items():
        signs = [1 if bit == "0" else -1 for bit in bits]
        value = sum(signs) if basis == "X" else sum(a*b for a, b in zip(signs, signs[1:]))
        total -= weight * value / len(bits)
    return total / sum(distribution.values())


def choices(source, backend):
    key = lambda c: rank(c.metrics, "esp")
    for mode, qc in [("o3", source), ("special", specialist(source, "vqe_two_local"))]:
        yield mode, min((compile_candidate(qc, backend, seed, mode) for seed in range(20)), key=key)
    yield "selected", min(candidates(source, backend), key=key)


def fresh_state(n, seed):
    rng = np.random.default_rng(seed)
    q = QuantumCircuit(n)
    for layer in range(4):
        for i in range(n):
            q.ry(float(rng.uniform(-np.pi, np.pi)), i)
        if layer < 3:
            for j in range(n):
                for i in range(j):
                    q.cx(i, j)
    q.measure_all()
    return q


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shots", type=int, default=32768)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.fresh:
        circuits = {f"random_{n}_{seed}": fresh_state(n, seed) for n in (6, 7) for seed in (101, 202)}
    else:
        circuits = load_suite(args.data / "circuits", [("vqe_two_local", n) for n in (6, 8)])
    rows = []
    for device in ("torino", "sherbrooke", "fez"):
        backend = get_device(device)
        sim = AerSimulator.from_backend(backend, method="density_matrix", max_parallel_threads=4)
        for cid, source in circuits.items():
            for basis in ("Z", "X"):
                qc = source.remove_final_measurements(inplace=False)
                if basis == "X":
                    qc.h(range(qc.num_qubits))
                qc.measure_all()
                ideal = energy_component(ideal_distribution(qc), basis)
                for mode, choice in choices(qc, backend):
                    circuit = choice.circuit
                    active = {q for gate in circuit if gate.name != "barrier" for q in gate.qubits}
                    if len(active) > 11:
                        raise ValueError(f"{len(active)} active qubits exceed simulation limit")
                    counts = sim.run(circuit, shots=args.shots, seed_simulator=42 + (basis == "X")).result().get_counts()
                    n = qc.num_qubits
                    terms = [(-1/n, (i,)) for i in range(n)] if basis == "X" else [
                        (-1/n, (i, i+1)) for i in range(n-1)]
                    rates = assignment(circuit, backend.target)
                    corrected = pauli_mean(counts, terms, rates)
                    raw = args.out / f"{device}_{cid}_{basis}_{mode}.json"
                    raw.write_text(json.dumps(dict(counts=counts, rates=rates)))
                    rows.append(dict(corrected=corrected, device=device, circuit=cid, mode=mode, method=choice.method,
                                     basis=basis, ideal=ideal, estimate=energy_component(counts, basis),
                                     log_esp=choice.metrics.log_esp, n_2q=choice.metrics.n_2q))
                pd.DataFrame(rows).to_csv(args.out / "components.csv", index=False)
                print(device, cid, basis, flush=True)
    table = pd.DataFrame(rows).groupby(["device", "circuit", "mode"])[["ideal", "estimate", "corrected"]].sum()
    table["error"] = (table.estimate - table.ideal).abs()
    table["corrected_error"] = (table.corrected - table.ideal).abs()
    table.to_csv(args.out / "energy.csv")
    print(table.error.unstack().mean())
    write_environment(args.out, experiment="ising_bench", args=vars(args))


if __name__ == "__main__":
    main()

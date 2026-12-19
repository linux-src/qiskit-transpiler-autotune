"""Small noisy simulations on backend snapshots, selecting O3 by estimated success."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from qiskit.quantum_info import hellinger_fidelity
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator

from qta.circuits import load_suite, get_device
from qta.esp_check import ideal_distribution
from qta.metrics import measure
from qta.path_layout import compile_line
from qta.runner import write_environment


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shots", type=int, default=32768)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    suite = [(f, n) for f in ("vqe_two_local", "qftentangled", "qft") for n in (6, 8)]
    circuits = load_suite(args.data / "circuits", suite)
    rows = []
    for device in ("torino", "sherbrooke", "fez"):
        backend = get_device(device)
        sim = AerSimulator.from_backend(backend, method="density_matrix", max_parallel_threads=4)
        for cid, source in circuits.items():
            ideal = ideal_distribution(source)
            plain = [generate_preset_pass_manager(3, backend=backend, seed_transpiler=i).run(source)
                     for i in range(20)]
            seed = max(range(20), key=lambda i: measure(plain[i], backend.target).log_esp)
            row = dict(device=device, circuit=cid, o3_seed=seed)
            for name, result in [("o3", plain[seed]), ("line", compile_line(source, backend))]:
                active = {q for gate in result if gate.name != "barrier" for q in gate.qubits}
                if len(active) > 11:
                    raise ValueError(f"Too many active qubits for density matrix: {len(active)}")
                counts = sim.run(result, shots=args.shots, seed_simulator=42).result().get_counts()
                row[name] = hellinger_fidelity(ideal, counts)
                row[name + "_n"] = measure(result, backend.target).n_2q
            row["delta"] = row["line"] - row["o3"]
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.out / "noise.csv", index=False)
            print(device, cid, round(row["delta"], 4), flush=True)
    write_environment(args.out, experiment="line_noise", args=vars(args))


if __name__ == "__main__":
    main()

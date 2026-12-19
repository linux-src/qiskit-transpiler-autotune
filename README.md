# qiskit-transpiler-autotune

Automatic per-circuit tuning of Qiskit transpiler passes (layout & routing) to reduce
two-qubit gate count and depth on noisy IBM devices.

## Setup

```bash
uv sync --extra dev --extra sim
```

`uv.lock` pins the package versions the experiments were run with.

## Experiments

```bash
# preset levels 0-3, 20 transpiler seeds each
.venv/bin/python -m qta.baseline --out results/baseline --seeds 20

# random search over layout/routing parameters, 40 configurations per circuit
.venv/bin/python -m qta.random_search --out results/random --trials 40

# comparison at an equal compile-time budget, tables and figures
.venv/bin/python -m qta.analysis --baseline results/baseline --search results/random --out results/report \
    --objective esp   # or n2q
```

Benchmark circuits come from MQT Bench and are cached as QPY in `<out>/circuits`
(or `--circuits-dir`), so all runs see identical circuits. Devices are the
`FakeSherbrooke` and `FakeTorino` snapshots from `qiskit-ibm-runtime`.
Each run also writes `environment.json` with package versions and the machine.
Run experiments one at a time: compile time is part of the comparison.

## Selecting a compiled circuit

```python
from qiskit import QuantumCircuit
from qiskit_ibm_runtime.fake_provider import FakeFez
from qta import optimize

qc = QuantumCircuit(8)
for target in range(8):
    qc.ry(0.17 * target, target)
    for control in range(target):
        qc.cx(control, target)
qc.measure_all()
result = optimize(qc, FakeFez(), objective="n_2q", seed=0)
print(result.method, result.metrics)
compiled = result.circuit
```

The selector keeps a standard O3 candidate and tries a logical rewrite when
applicable. For a path it also tries physical placements scored by calibrated
edge errors alone and by edge, pulse and readout errors together. Identical
layouts are compiled once. It compares final circuits using `n_2q`, `depth`
or `esp`. The latter estimates success from calibration and can disagree with
observed accuracy. This is a fixed candidate set with no wall-clock deadline.
Use static logical inputs. The circuit is never submitted to a device.

For GHZ preparation **only on an all-zero input**, call the separate
`qta.selector.compile_ghz(qc, backend, slack=0.0)`. It accepts a single H
followed by a CX tree spanning all wires and optional final measurements.
It can change the root and does not preserve the operator on arbitrary inputs.
The scheduler tries each hardware root and prioritizes long branches.
A slack of 0.25 admits schedules up to 25% longer in logical two-qubit
layers and scores them with readout costs. A warning about unit error means
the circuit should only be used as a connectivity diagnostic.

## Reproducing the selector experiments

Run from the repository root in the pinned environment with the SABRE patch
flags unset. Use fresh output directories. Keep timing runs sequential.
The first command requires the same cached MQT inputs for direct comparison.
The remaining runs can generate their own inputs in the indicated directories.

```bash
D=../data
python -m qta.selector_bench "$D" "$D/selector_main"
python -m qta.selector_bench "$D" "$D/selector_fourier" --devices fez --families qft qftentangled --sizes 24 40
python -m qta.selector_bench "$D" "$D/selector_wide" --devices fez --fresh --families ghz --sizes 64 80 100 127
python -m qta.selector_bench "$D" "$D/selector_amp" --devices fez --fresh --families vqe_real_amp --sizes 64 80 100 127
python -m qta.selector_bench "$D/selector_wide" "$D/selector_full" --devices fez --families ghz --sizes 156
for run in selector_main selector_fourier selector_wide selector_amp selector_full; do
    python -m qta.selector_report "$D/$run"
done
python -m qta.ghz_bench "$D/selector_wide" "$D/ghz_tree"
python -m qta.ghz_bench "$D/selector_wide" "$D/ghz_slack" --slack 0.25
python -m qta.ghz_check "$D/selector_wide" "$D/ghz_tree"
python -m qta.ghz_control "$D/selector_wide" "$D/ghz_control"
python -m qta.pilot_policy "$D" "$D/pilot_policy"
python -m qta.ising_bench "$D" "$D/ising_repeat"
python -m qta.ising_bench "$D" "$D/ising_fresh" --fresh
python -m qta.selector_figures "$D" ../figures/thesis/selector
```

In runs.csv, plain and special rows store incremental seconds per seed.
Each selector row repeats the entire selector time. Count this once per
device and circuit. The report takes separate optima for each metric,
which may belong to different runs. The specialist controls are Qiskit
linear-function collection and high-level synthesis for TwoLocal, and
`synth_qft_line` with matching phase cutoff and classical order for QFT.
The pilot policy requires archived SABRE trials. The Ising runs require
the sim extra and evaluate fixed states, without variational minimization.
They write raw counts and local assignment probabilities alongside energy
estimates. Use `OMP_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=1` for these runs.

## Structured synthesis before routing

```python
from qta.path_layout import compile_line

compiled = compile_line(circuit, backend)
```

Use this candidate for static programs with dense CX layers or Fourier-like
Hadamard/controlled-phase networks. CX blocks are verified using binary parity
masks. The phase network uses the parity transport construction of
[Dreier et al.](https://arxiv.org/abs/2501.14020), with angles extracted from
the input. If every wire is measured, final swaps can be folded into classical
destinations. An error-weighted beam search places a line on the target.
When placement fails, O3 chooses the layout. There is no universal guarantee
of a smaller circuit. Use `qta.rewrite.optimize` for the logical rewrite alone.
Its optional `zero_input=True` specialization is valid only on all-zero inputs
and is disabled in the line experiments.

Run these sequentially from the repository root with the archived data directory
as D. Keep QTA_SABRE_COMMUTE and QTA_SABRE_ABSORB unset. The transfer test is
standalone. Comparing to the original portfolio requires its saved K=20 report.

```bash
D=../data
python -m qta.rewrite_bench --circuits-dir "$D/circuits" --out "$D/rewrite_vqe"
python -m qta.rewrite_bench --circuits-dir "$D/circuits" --out "$D/rewrite_fourier" --families qft qftentangled --complete-only
python -m qta.line_bench "$D" "$D/line_sparse"
python -m qta.line_transfer "$D/line_transfer"
python -m qta.line_check "$D" "$D/line_sparse"
python -m qta.line_report "$D" ../figures/thesis/line
python -m qta.line_noise "$D" "$D/line_noise"  # requires the sim extra
```

The `unplaced` column is the diagnostic run from rewrite_bench. The original
run used a complete phase graph. To reproduce it, pass `--complete-only` to
the Fourier benchmark. The primary comparison includes preprocessing and
placement in one candidate versus the best gate count from 20 O3 trials.
The time limit is checked retrospectively.

Archived mode trials and hardware results can be analysed offline.

```bash
python -m qta.validation "$D" "$D/validation"
python -m qta.adaptive_sabre "$D" "$D/adaptive_sabre"
```

## Tests

```bash
.venv/bin/pytest
```

## License

Apache-2.0

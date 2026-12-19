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

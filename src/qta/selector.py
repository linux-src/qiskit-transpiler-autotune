"""Select a compiled static circuit using post-translation metrics."""

import warnings
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.circuit import ControlFlowOp
from qiskit.transpiler import generate_preset_pass_manager

from qta.metrics import CircuitMetrics, measure
from qta.path_layout import line_layout, measured_permutation
from qta.rewrite import optimize


@dataclass(frozen=True)
class Candidate:
    method: str
    circuit: QuantumCircuit
    metrics: CircuitMetrics


def compile_candidate(source, backend, seed, method, layout=None):
    pm = generate_preset_pass_manager(3, backend=backend, seed_transpiler=seed, initial_layout=layout)
    circuit = pm.run(source)
    return Candidate(method, circuit, measure(circuit, backend.target))


def candidates(source, backend, seed=0):
    """Yield the default first, then distinct rewrites and physical paths."""
    yield compile_candidate(source, backend, seed, "o3")
    if any(isinstance(inst.operation, ControlFlowOp) for inst in source.data):
        return
    reduced = measured_permutation(optimize(source))
    if reduced is not source:
        yield compile_candidate(reduced, backend, seed, "rewrite")
    seen = set()
    for method, calibrated in (("readout", True), ("edges", False)):
        layout = line_layout(reduced, backend.target, calibrated=calibrated)
        if layout is not None and tuple(layout) not in seen:
            seen.add(tuple(layout))
            yield compile_candidate(reduced, backend, seed, method, layout)


def rank(metrics, objective):
    if objective == "n_2q":
        return metrics.n_2q, -metrics.log_esp, metrics.depth
    if objective == "esp":
        return -metrics.log_esp, metrics.n_2q, metrics.depth
    if objective == "depth":
        return metrics.depth, metrics.n_2q, -metrics.log_esp
    raise ValueError(f"Unknown objective: {objective}")


def select(source, backend, *, seed=0, objective="n_2q"):
    """Return a Candidate. ESP is a calibration proxy, not measured fidelity."""
    if objective not in ("esp", "n_2q", "depth"):
        raise ValueError(f"Unknown objective: {objective}")
    return min(candidates(source, backend, seed), key=lambda c: rank(c.metrics, objective))


def compile_ghz(source, backend, seed=0, *, slack=0.):
    """Compile a recognized GHZ preparation. Requires all input wires initialized to zero."""
    from qta.ghz import prepare_ghz

    prepared = prepare_ghz(source, backend.target, slack=slack)
    if prepared is None:
        raise ValueError("Expected GHZ preparation and a connected target of sufficient size")
    tree, layout = prepared
    result = compile_candidate(tree, backend, seed, "ghz", layout)
    if result.metrics.log_esp == float("-inf"):
        warnings.warn("At least one operation has calibrated error >= 1. Check the target before execution.",
                      RuntimeWarning, stacklevel=2)
    return result

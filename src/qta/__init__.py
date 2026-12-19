"""Automatic tuning of Qiskit transpiler layout and routing passes."""

__version__ = "0.1.0"


def optimize(circuit, backend, *, objective="n_2q", seed=0):
    """Compile and return the best static candidate by n_2q, depth, or estimated success (esp)."""
    from qta.selector import select

    return select(circuit, backend, objective=objective, seed=seed)

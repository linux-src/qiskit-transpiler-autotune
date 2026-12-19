import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

from qta.path_layout import compile_line, line_layout, measured_permutation
from qta.rewrite import compress, linear_map, optimize, shorter, specialize_zero
from qta.twine import twine
from qta.commute_equivalence import output_distribution
from qta.esp_check import ideal_distribution


def layered(n):
    q = QuantumCircuit(n)
    for _ in range(3):
        for i in range(n):
            q.ry(.3 * i + .7, i)
        for j in range(n):
            for i in range(j):
                q.cx(i, j)
    return q


def phases(n):
    rng = np.random.default_rng(42)
    q = QuantumCircuit(n)
    for i in range(n):
        q.h(i)
        for j in range(i + 1, n):
            q.cp(float(rng.normal()), i, j)
    return q


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_exact_rewrites(n):
    q = layered(n)
    reduced = compress(q)
    assert reduced.count_ops()["cx"] == 3 * (n - 1)
    assert Operator(q).equiv(Operator(reduced))
    q = phases(n)
    assert twine(q).count_ops()["cx"] == n * n - 1
    assert Operator(q).equiv(Operator(twine(q)))


def test_random_linear():
    rng = np.random.default_rng(7)
    for n in range(2, 12):
        for _ in range(20):
            gates = [tuple(map(int, rng.choice(n, 2, replace=False))) for _ in range(3 * n)]
            result = shorter(n, gates)
            assert len(result) <= len(gates)
            assert linear_map(n, gates) == linear_map(n, result)


def test_zero_is_opt_in():
    q = QuantumCircuit(4)
    q.x(0)
    q.h(1)
    q.cp(.23, 1, 0)
    q.cz(1, 2)
    q.cx(0, 3)
    q.swap(1, 3)
    q.cx(2, 3, ctrl_state=0)
    assert Operator(q).equiv(Operator(optimize(q)))
    assert Statevector(q).equiv(Statevector(specialize_zero(q)))
    assert not Operator(q).equiv(Operator(specialize_zero(q)))


def test_invalid_phase_order_and_open_controls():
    q = phases(5)
    q.cp(.1, 0, 1)
    assert twine(q) is q
    q.cx(0, 1, ctrl_state=0)
    q.cx(0, 1)
    q.cx(0, 1)
    assert Operator(q).equiv(Operator(compress(q)))


def test_partial_measurement_keeps_swaps():
    q = QuantumCircuit(3, 1)
    q.swap(0, 1)
    q.measure(0, 0)
    assert measured_permutation(q) is q


@pytest.mark.parametrize("source", [phases(5), layered(5)])
def test_end_to_end(source):
    backend = GenericBackendV2(7, coupling_map=CouplingMap.from_line(7), seed=12)
    q = QuantumCircuit(5)
    q.ry(.4, 1)
    q.x(3)
    q.compose(source, inplace=True)
    q.measure_all()
    reduced = measured_permutation(optimize(q))
    path = line_layout(reduced, backend.target)
    assert path is not None and len(set(path)) == 5
    assert all(abs(a - b) == 1 for a, b in zip(path, path[1:]))
    result = compile_line(q, backend)
    assert output_distribution(result) == pytest.approx({k: v for k, v in ideal_distribution(q).items()
                                                        if v > 1e-12}, abs=1e-10)


def test_sparse_phase_network_with_repeated_and_negative_angles():
    q = QuantumCircuit(6)
    for i in range(6):
        q.h(i)
        for j in range(i + 1, min(i + 4, 6)):
            q.cp(.37, i, j)
            q.cp(-.16, j, i)
    q.global_phase = .8
    assert twine(q) is not q
    assert np.allclose(Operator(q).data, Operator(twine(q)).data)


def test_disjoint_interleaving_and_barriers():
    q = QuantumCircuit(5)
    q.cx(0, 1)
    q.h(3)
    q.cx(0, 1)
    q.cx(1, 2)
    q.barrier()
    q.cx(1, 2)
    assert compress(q).count_ops()["cx"] == 2
    assert Operator(q).equiv(Operator(compress(q)))

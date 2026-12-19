import pytest
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import CouplingMap

from qta.ghz import ghz_prefix, prepare_ghz, schedule
from qta.path_layout import line_layout
from qta.selector import candidates, compile_ghz, rank, select


def backend():
    return GenericBackendV2(8, coupling_map=CouplingMap.from_line(8), seed=12)


def ghz(n=7):
    qc = QuantumCircuit(n)
    qc.h(n - 1)
    for i in range(n - 1, 0, -1):
        qc.cx(i, i-1)
    return qc


def test_schedule_parallelizes_disjoint_calls():
    plan = schedule(0, {0: [1, 2], 2: [3, 4], 3: [5]})
    assert plan[0] == (1, 0, 2)
    assert plan[-1][0] == 3
    for t, u, v in plan:
        assert all(not {u, v}.intersection([a, b]) for k, a, b in plan if k == t and (a, b) != (u, v))


def test_ghz_requires_explicit_state_preparation():
    b = backend()
    q = ghz()
    tree, layout = prepare_ghz(q, b.target)
    assert Statevector(tree).equiv(Statevector(q))
    assert not Operator(tree).equiv(Operator(q))
    assert len(set(layout)) == 7
    q.measure_all()
    assert compile_ghz(q, b).metrics.depth_2q < 6
    assert all(c.method != "ghz" for c in candidates(q, b))
    q.x(2)
    assert not ghz_prefix(q)
    with pytest.raises(ValueError):
        compile_ghz(q, b)


def test_refuse_invalid_fanout():
    q = QuantumCircuit(3)
    q.h(0)
    q.cx(0, 1)
    q.cx(2, 1)
    assert not ghz_prefix(q)
    q = QuantumCircuit(2)
    q.h(0)
    q.cx(0, 1, ctrl_state=0)
    assert not ghz_prefix(q)


def test_readout_layout_avoids_bad_endpoint():
    b = backend()
    q = ghz(4)
    q.measure_all()
    for pair, prop in b.target["cx"].items():
        prop.error = .001 if max(pair) <= 3 else .01
    for pair, prop in b.target["measure"].items():
        prop.error = .9 if pair == (0,) else .01
    assert 0 in line_layout(q, b.target)
    assert 0 not in line_layout(q, b.target, calibrated=True)


@pytest.mark.parametrize("objective", ["esp", "n_2q", "depth"])
def test_selector_keeps_baseline(objective):
    q = ghz()
    q.measure_all()
    b = backend()
    score = rank(select(q, b, objective=objective).metrics, objective)
    assert score == min(rank(c.metrics, objective) for c in candidates(q, b))


def test_public_entry_point_and_bad_objective():
    from qta import optimize

    qc = ghz()
    qc.measure_all()
    assert optimize(qc, backend()).metrics.n_2q == 6
    with pytest.raises(ValueError):
        optimize(qc, backend(), objective="accuracy")


def test_scheduled_tree_preserves_coherence_and_detects_phase_flip():
    from qta.ghz_check import check

    qc = ghz()
    qc.measure_all()
    assert check(compile_ghz(qc, backend(), slack=.25).circuit, 7) == pytest.approx((1, 1), abs=1e-10)
    wrong = ghz()
    wrong.z(0)
    wrong.measure_all()
    with pytest.raises(ValueError, match="stabilizer"):
        check(wrong, 7)


def test_fifo_control_and_limits():
    children = {0: [1, 2], 2: [3], 3: [4]}
    assert schedule(0, children, prioritize=False)[-1][0] == 4
    assert schedule(0, children)[-1][0] == 3
    with pytest.raises(ValueError, match="slack"):
        prepare_ghz(ghz(), backend().target, slack=-.1)

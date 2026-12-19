import pytest
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2

from qta.readout import assignment, pauli_mean


def test_asymmetric_independent_noise_on_10():
    # c1 is 1 and c0 is 0. P(c1 flips)=.3 and P(c0 flips)=.1.
    counts = {"10": 63, "11": 7, "00": 27, "01": 3}
    rates = [(.1, .2), (.15, .3)]
    assert pauli_mean(counts, [(1., (0, 1))], rates) == pytest.approx(-1)
    assert pauli_mean(counts, [(.5, (0,)), (.5, (1,))], rates) == pytest.approx(0)


def test_assignment_order_and_missing_measurements():
    q = QuantumCircuit(2, 2)
    target = GenericBackendV2(2, seed=3).target
    q.measure(0, 1)
    with pytest.raises(ValueError):
        assignment(q, target)
    q.measure(1, 0)
    assert assignment(q, target)[0][0] == target["measure"][1,].error


def test_invalid_calibration_and_keys():
    for rates in [[(.5, .5)], [(-.1, .3)]]:
        with pytest.raises(ValueError):
            pauli_mean({"1": 100}, [(1., (0,))], rates)
    with pytest.raises(ValueError):
        pauli_mean({"0": 100}, [(1., (0, 0))], [(.1, .1)])
    with pytest.raises(ValueError):
        pauli_mean({"00": 100}, [(1., (0,))], [(.1, .1)])


def test_energy_matches_independent_matrix_calculation():
    pytest.importorskip("qiskit_aer")
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from qta.esp_check import ideal_distribution
    from qta.ising_bench import energy_component, fresh_state

    q = fresh_state(4, 101).remove_final_measurements(inplace=False)
    operator = SparsePauliOp.from_list([(word, -.25) for word in
                                        ["ZZII", "IZZI", "IIZZ", "XIII", "IXII", "IIXI", "IIIX"]])
    expected = Statevector(q).expectation_value(operator).real
    z = q.copy()
    z.measure_all()
    q.h(range(4))
    q.measure_all()
    actual = energy_component(ideal_distribution(z), "Z") + energy_component(ideal_distribution(q), "X")
    assert actual == pytest.approx(expected)

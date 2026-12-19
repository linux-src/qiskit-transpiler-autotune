import pytest
from qiskit import ClassicalRegister
from qiskit.quantum_info import Operator
from qiskit.synthesis import synth_qft_full

from qta.selector_bench import specialist


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_specialist_preserves_fourier_angles_and_measurement_order(degree):
    q = synth_qft_full(6, do_swaps=False, approximation_degree=degree)
    q.add_register(ClassicalRegister(6))
    q.measure(range(6), list(reversed(range(6))))
    control = specialist(q, "qft")
    restored = control.remove_final_measurements(inplace=False)
    for i in range(3):
        restored.swap(i, 5-i)
    assert Operator(q.remove_final_measurements(inplace=False)).equiv(Operator(restored))


def test_summary_counts_shared_time_once_and_rejects_missing_trials():
    import pandas as pd
    from qta.selector_report import summarize

    rows = pd.DataFrame([
        dict(mode="plain", seed=0, seconds=2, n_2q=11, depth=20, log_esp=-1.),
        dict(mode="plain", seed=1, seconds=3, n_2q=12, depth=18, log_esp=-.9),
        dict(mode="o3", seed=0, seconds=4, n_2q=11, depth=20, log_esp=-1.),
        dict(mode="readout", seed=0, seconds=4, n_2q=8, depth=17, log_esp=-1.1),
    ]).assign(family="ghz")
    summary = summarize(rows, seeds=2)
    assert summary["budget"] == 5 and summary["elapsed"] == 4
    assert summary["best_esp"] == "o3" and summary["best_count"] == "readout"
    with pytest.raises(ValueError):
        summarize(rows, seeds=20)

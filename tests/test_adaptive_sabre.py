from qta.adaptive_sabre import replay


def test_replay_observes_only_completed_attempts():
    a = [(1, 10), (1, 9), (1, 6)]
    b = [(1, 12), (1, 5), (1, 3)]
    assert replay([a, b], 3, 10, 1) == (9, 3)
    assert replay([a, b], 4, 1, 1) == (5, 4)
    assert replay([a, b], 2.5, 10, 1) == (10, 2)

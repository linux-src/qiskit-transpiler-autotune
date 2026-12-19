from qta.pilot_policy import schedule as pilot


def test_pilot_cannot_use_unfinished_attempts():
    a = [(1., 10), (1., 6)]
    b = [(1., 11), (1., 3)]
    assert pilot([a, b], 2.9, .2) == 10
    assert pilot([a, b], 3, .2) == 3
    assert pilot([a, b], 3, -.2) == 6

import numpy as np
import pandas as pd
import pytest

from qta.validation import clustered


def test_clustered_uses_original_weights():
    frame = pd.DataFrame(dict(family=["a", "a", "a", "b"], log_ratio=np.log([.5, .5, .5, 1.])))
    result = clustered(frame, "family")
    assert result["clusters"] == 2
    assert result["ratio"] == pytest.approx(.5 ** .75)
    assert result["equal_weight"] == pytest.approx(.5 ** .5)
    assert result["worst_leave_one_out"] == pytest.approx(1)
    assert (result["low"], result["high"]) == pytest.approx((.5, 1.))

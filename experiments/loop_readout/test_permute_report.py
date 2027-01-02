from copy import deepcopy
import numpy as np
import pytest
from .permute_report import differential, score_rows, audit_effects, bundle
from .test_permutation_effects import case


def test_public_checks_and_question_unit():
    s, g, ix = case(101)
    t, _, _ = case(31)
    x = [s, t, s, s]
    y = [t, t, t, s]
    scores = differential(x, y, g, ix)
    rows, h = score_rows(dict(seed=211), scores)
    assert len(rows) == 5 and float(rows[3]["raw"]) == 0.0
    assert float(rows[4]["raw"]) == -float(rows[2]["raw"])
    audit_effects(rows, h, 40)
    bad = deepcopy(rows)
    bad[0]["content"] += 0.01
    with pytest.raises(ValueError):
        audit_effects(bad, h, 40)
    with pytest.raises(ValueError):
        audit_effects(rows, h[:-1], 40)
    assert np.allclose(bundle([scores, scores, scores])["raw"], scores["raw"])
    with pytest.raises(ValueError):
        bundle([scores, scores])

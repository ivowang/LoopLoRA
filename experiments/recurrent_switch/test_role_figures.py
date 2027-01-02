import pytest

pytest.importorskip("matplotlib")
from .role_figures import placement, coupled, path_diagram, paint
from . import TASKS, BUDGETS
from .path_metrics import PARTS


def dummy():
    rows = []
    for i, t in enumerate(TASKS):
        for j, n in enumerate(BUDGETS):
            for k, phase in enumerate(("acquisition", "later")):
                for metric in ("answer_logp", "success_pct"):
                    span = (3 - j + i) * (-0.4 if k else 0.7)
                    anchor, scale = (0, 10) if metric == "success_pct" else (-2, 0.2)
                    data = [
                        anchor + scale * v
                        for v in [3.7, 3.8, 3.8 + span, 3.8 + span * 0.6]
                    ]
                    r = dict(
                        zip(("before", "early", "late", "after"), data, strict=True)
                    )
                    rows.append(
                        dict(
                            **r,
                            task=t,
                            budget=n,
                            metric=metric,
                            phase=phase,
                            placement=span * scale,
                            placement_lo=(span - 0.4) * scale,
                            placement_hi=(span + 0.4) * scale,
                        )
                    )
    return rows


def test_roles_and_bad_direction():
    data = dummy()
    for diagram in (placement, coupled):
        assert paint(diagram, data).startswith(b"\x89PNG")
    data[1]["placement"] *= -1
    with pytest.raises(ValueError):
        placement(data)


def test_path_without_assuming_sign():
    data = []
    for row in dummy():
        if row["metric"] == "answer_logp":
            v = row["placement"]
            terms = dict(zip(PARTS, [v, -v, 0, 0.2 * v], strict=True))
            data.append(dict(row, field="answer", interaction=0.2 * v, **terms))
    assert paint(path_diagram, data).startswith(b"\x89PNG")
    data[0]["link"] += 1
    with pytest.raises(ValueError):
        path_diagram(data)

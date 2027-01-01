from .records import DEV
from .publish import stage_page, matrix, pct, signed
import pytest


def dev():
    for order in ("seq", "mixed"):
        for step in (0, 64, 128, 192):
            if order == "mixed" and not step:
                continue
            for k, suite in enumerate(DEV, 1):
                n = 96 if k < 4 else 297
                yield dict(
                    mode="dev",
                    point=f"{order}-sft-{step:03d}" if step else "start",
                    depth=4,
                    suite=suite,
                    success=k,
                    n=n,
                    score=100 * k / n,
                )


def test_matrix_and_ties():
    assert signed(-0.0000001) == "0.00"
    assert signed(3.125) == "+3.13"
    assert pct(3.125) == "3.13"
    rows = list(dev())
    s = matrix(rows, "seq-sft", 4)
    assert "| 64 | 数学 | 1.04 (1) | 2.08 (2) | 3.13 (3) | 2.08 | 1.35 (4) |" in s
    assert "混合" in matrix(rows, "mixed-sft", 4)
    with pytest.raises(ValueError):
        matrix(rows[:-1], "mixed-sft", 4)
    with pytest.raises(ValueError):
        matrix(rows + [rows[0]], "seq-sft", 4)
    rows[0].update(n=97)
    with pytest.raises(ValueError):
        matrix(rows, "seq-sft", 4)


def test_stages_only_show_complete_pairs():
    rows = list(dev())
    md = stage_page(rows)
    assert "GRPO" not in md and "SFT" in md
    assert md.count("三领域均分") == 2
    assert "### " not in stage_page(rows[:-1])
    with pytest.raises(ValueError):
        stage_page(rows, complete=True)


def test_external_requires_matched_suite_and_counts():
    from .publish import external_page
    from .records import PUBLIC

    scores = []
    effects = []
    for k in PUBLIC:
        for name, c in (("start", 1), ("seq-sft-192", 2), ("mixed-sft-192", 1)):
            scores.append(
                dict(
                    mode="external",
                    depth=4,
                    suite=k,
                    point=name,
                    n=4,
                    success=c,
                    score=25 * c,
                    truncated_passes=0,
                    loose=75,
                    strict_constraints=51.125,
                    loose_constraints=78.5,
                )
            )
        effects.append(
            dict(
                mode="external",
                depth=4,
                suite=k,
                objective="sft",
                n=4,
                first=50.0,
                second=25.0,
                win=2,
                loss=1,
                tie=1,
                diff=25.0,
                low=-50.0,
                high=75.0,
            )
        )
    page = external_page(scores, effects)
    assert "MATH-500 | 4 | 25.00 (1) | 50.00 (2) | 25.00 (1) | +25.00 |" in page
    assert "51.13" in page and "78.50" in page
    assert "串行" in page
    with pytest.raises(ValueError):
        external_page(scores, effects, complete=True)
    assert external_page(scores[:-1], effects) is None
    effects[0]["loss"] = 2
    with pytest.raises(ValueError):
        external_page(scores, effects)

import pytest

from .math_judge import boxed, evaluate, normalize


def test_boxed_last():
    assert boxed(r"\boxed{01} then \boxed{\dfrac{2}{3}}.") == r"\dfrac{2}{3}"
    for ans in ("", "there is no box", r"\boxed{4} then \boxed{", r"\boxed{}"):
        assert boxed(ans) is None


@pytest.mark.parametrize(
    ("ans", "ref", "want"),
    [
        (r"\boxed{\frac{4}{6}}", r"\frac{2}{3}", True),
        (r"\boxed{1,100}", "1100", True),
        (r"\boxed{+001}", "1", True),
        (r"\boxed{-3.0}", "-3", True),
        (r"\boxed{\sqrt{8}}", r"2\sqrt{2}", True),
        (r"\boxed{12} \boxed{13}", "12", False),
        (r"12", "12", False),
        (r"\boxed{1,2}", "12", False),
        (r"\boxed{0.01}", "0", False),
        (r"\boxed{1/0}", "0", False),
        (r"\boxed{1.999999999}", "2", False),
        (r"\boxed{a different letter}", "B", False),
        (r"\boxed{1\text{ or }2}", "1", False),
        (r"\boxed{2^2^2^9^9^9}", "1", False),
        (r"\boxed{__import__('sys')}", "1", False),
    ],
)
def test_math(ans, ref, want):
    result = evaluate(ans, normalize({"ground_truth": ref}))
    assert result["score"] is want


def test_no_empty_truth():
    with pytest.raises(ValueError):
        normalize({"ground_truth": ""})


@pytest.mark.parametrize(
    "bad",
    [
        r"<think>reason \boxed{2}",
        r"\boxed{1+1\approx 20}",
        r"\boxed{2\sim 5}",
        r"\boxed{2 \ne 5}",
        r"\boxed{2\unknown}",
        r"\boxed{2<3}",
        r"\boxed{2\approx 5}",
        r"\boxed{1+1\quad \text{or }1}",
    ],
)
def test_unfinished_and_partial_numeric(bad):
    assert not evaluate(bad, {"gold": "2"})["score"]


def test_finished_thinking_arithmetic():
    assert evaluate(r"<think>inspect</think> answer \boxed{\sqrt{4}}", {"gold": "2"})["score"]


def test_degree_suffix_on_scalar():
    for s in (r"90^\circ", r"90^{\circ}", "90°"):
        assert evaluate(r"\boxed{" + s + "}", {"gold": "90"})["score"]
        assert not evaluate(r"\boxed{" + s + "}", {"gold": "9"})["score"]

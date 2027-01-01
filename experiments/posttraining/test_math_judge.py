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

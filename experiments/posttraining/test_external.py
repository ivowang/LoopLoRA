import os
import pytest

from .external import render, arc_dev, choice, datasets
from .scoring import score


def test_choice_and_math():
    row = {
        "question": "Who?",
        "choices": {"text": ["someone", "nobody", "uncertain"], "label": ["1", "2", "3"]},
        "answerKey": "2",
    }
    text, options, index = choice(row)
    assert "A. someone" in text and "B. nobody" in text and options == "ABC" and index == 1
    prompt, truth = render("gsm8k", {"question": "two plus three", "answer": "4 plus 1 is 5 #### 5"})
    assert "####" not in prompt and "4 plus 1" not in prompt and truth["gold"] == "5"


def test_paths():
    assert sum(k in datasets() for k in ("humanevalplus", "mbppplus", "livecodebench_v6")) == 3
    assert "arc_challenge_dev" not in datasets()


def test_general_overlap():
    if not os.environ.get("PS_DATA"):
        pytest.skip("public data unavailable")
    rows = list(arc_dev())
    assert len(rows) == 297
    assert all(x["id"] not in ("MCAS_2000_8_10", "Mercury_7175455") for x in rows)


def test_graders_preserve_order():
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return {1: r"\boxed{2}", 4: r"\boxed{3}"}.get(ids[0] if ids else 0, "")

    rows = [
        {"uid": "a", "domain": "math", "truth": {"gold": "2"}},
        {"uid": "b", "domain": "math", "truth": {"gold": "3"}},
    ]
    outputs = [{"ids": [1, 2]}, {"ids": [2]}, {"ids": [4, 0]}, {"ids": [1]}]
    got = score(rows, outputs, Tokenizer(), 2)
    assert [x["score"] for x in got] == [True, False, True, False]
    assert [x["sample"] for x in got] == [0, 1, 0, 1]
    assert [x["uid"] for x in got] == ["a", "a", "b", "b"]
    assert got[1]["empty"]

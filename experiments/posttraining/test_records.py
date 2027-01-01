import json
import gzip
import pytest

from .common import digest, sha, write
from .records import panel_scores, blocks, aligned, stage_scores, replicate_order


def make(tmp_path):
    folder = tmp_path / "eval/start/d4/dev/math"
    folder.mkdir(parents=True)
    answers = [
        {"ids": [1], "uid": "a", "sample": 0, "end": "stop"},
        {"ids": [2], "uid": "b", "sample": 0, "end": "stop"},
    ]
    scores = [
        dict(
            uid=r["uid"],
            sample=0,
            end="stop",
            score=i == 0,
            status="pass" if i == 0 else "wrong",
            empty=False,
            n_tokens=1,
        )
        for i, r in enumerate(answers)
    ]
    for name, rows in (("generations", answers), ("scores", scores)):
        with gzip.open(folder / (name + ".json.gz"), "wt") as f:
            json.dump(rows, f)
    cfg = dict(n=2, group=1, depth=4, point="start", mode="dev", suite="math")
    write(
        folder / "generated.json",
        dict(
            sha256=sha(folder / "generations.json.gz"),
            settings=cfg,
            seconds=1.0,
            tokens=2,
            prompt_tokens=10,
        ),
    )
    write(
        folder / "complete.json",
        dict(
            draw=sha(folder / "generations.json.gz"),
            scores=sha(folder / "scores.json.gz"),
            n=2,
            successes=1,
            inputs=digest(cfg),
            truncated=0,
            seconds=0.01,
        ),
    )
    return folder, scores


def test_panel_tamper(tmp_path):
    path, rows = make(tmp_path)
    seen, record = panel_scores(path)
    assert rows == seen and record["score"] == 50.0
    (path / "scores.json.gz").write_bytes(b"123")
    with pytest.raises(ValueError):
        panel_scores(path)


def test_matching():
    x = [{"uid": "a", "score": 1}, {"uid": "b", "score": 0}]
    y = [{"uid": "a", "score": 0}, {"uid": "b", "score": 1}]
    with pytest.raises(ValueError):
        aligned(x, y[::-1])
    assert aligned(x, y).tolist() == [[1, 0], [0, 1]]
    panels = {
        ("start", 4, "dev", "math"): x,
        **{("seq-rl-" + s, 4, "dev", "math"): y for s in ("064", "128", "192")},
    }
    assert stage_scores(panels, "seq-rl", 4, "math").shape == (4, 2)


def test_training_progress():
    ordered = [
        dict(prompts=["a", "b"], counts={"math": 2}, step=1, loss=0.5, tokens=100),
        dict(prompts=["c", "d"], counts={"math": 2}, step=2, loss=0.25, tokens=200),
    ]
    assert replicate_order(ordered) == digest([["a", "b"], ["c", "d"]])
    assert blocks(ordered, 2)[0]["loss"] == 0.375
    with pytest.raises(ValueError):
        replicate_order([ordered[0], ordered[0]])

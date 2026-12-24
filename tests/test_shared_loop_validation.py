from copy import deepcopy
from types import SimpleNamespace

import pytest

from experiments.shared_loop.validation import anonymous, check_gradients, rescore
from looplora.backends import ByteTokenizer
from looplora.run import measured_score


def test_anonymous_does_not_read_task_label_or_answer():
    tok = ByteTokenizer()
    a = {"id": "hi", "task": "a", "prompt": "abc", "target": "x"}
    b = dict(a, task="b", target="cat", id="a")
    c = dict(a, prompt="a different prompt")
    first, _, _ = anonymous(tok, [a, c])
    second, _, _ = anonymous(tok, [c, b])
    assert first == second
    ids, restore, clipped = anonymous(tok, [dict(a, prompt="x"*2000)])
    assert restore == [0] and len(ids[0]) == 1856 and clipped == [True]


def test_steps_really_train_and_history_is_active_after_first_update():
    t = SimpleNamespace(kind="lag", strength=1.)
    p = {"history_norm":0., "a":{"ce":0.}, "b0":{"ce":1.}, "b1":{"ce":2.}}
    p1 = deepcopy(p)
    p1["a"]["ce"] = .1
    check_gradients([p, p1], t, 1)
    with pytest.raises(ValueError):
        check_gradients([p, p1], t, 2)
    p1["history_norm"] = .2
    check_gradients([p, p1], t, 2)
    bad = deepcopy(p1)
    bad["b1"]["ce"] = 0.
    with pytest.raises(ValueError):
        check_gradients([p, bad], t, 2)


def test_untrusted_prediction_history_is_rescored():
    rows = [{"id": "1", "target":"a"}, {"id": "2", "target":"a"}]
    preds = [{"id": row["id"], "prediction": "a", "finish_reason":"stop"} for row in rows]
    task = "C-STANCE"
    mark = measured_score(task, rows, ["a", "a"])
    rescore(rows, task, preds, mark)
    with pytest.raises(ValueError):
        rescore(rows, task, list(reversed(preds)), mark)
    for key, value in [("finish_reason", "abort"), ("prediction","b")]:
        with pytest.raises(ValueError):
            rescore(rows, task, [preds[0], preds[1] | {key:value}], mark)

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


def test_audit_proves_all_entries_and_aggregate_values():
    from experiments.shared_loop.validation import verify_audit_rows
    rows = {"C-STANCE": [{"id":"a", "target":"a"}, {"id":"b", "target":"a"}]}
    values = [dict(id=x, prediction=x, finish_reason="stop", prompt_truncated=False, generated=2)
              for x in ("a", "b")]
    scores = {"C-STANCE": measured_score("C-STANCE", rows["C-STANCE"], ["a", "b"])}
    receipt = dict(scores=scores, count=2, at_cap=0, prompt_clipped=0, average=100*scores["C-STANCE"]["score"])
    verify_audit_rows(receipt, rows, values)
    for invalid in (values[:-1], values + values, values[::-1], [values[0] | {"generated":193}, values[1]]):
        with pytest.raises(ValueError):
            verify_audit_rows(receipt, rows, invalid)
    for key in ("count", "at_cap", "prompt_clipped", "average"):
        with pytest.raises(ValueError):
            verify_audit_rows(receipt | {key:receipt[key]+1}, rows, values)
    for k in (0,1,192.,True):
        with pytest.raises(ValueError):
            verify_audit_rows(receipt | {"at_cap":1}, rows, [values[0] | {"finish_reason":"length","generated":k},
                                                               values[1]])


def test_audit_binds_call_counts_and_actual_prefix_layout():
    from experiments.shared_loop.protocol import digest
    from experiments.shared_loop.validation import verify_inputs
    ids = [digest([1]),digest([2])]
    rows = [{"prefix_sha256":a} for a in ids]
    record = dict(input_order=digest(sorted(ids)),calls=dict(forwards=2,tokens=3,projections=24))
    verify_inputs(record,rows,ids,24)
    verify_inputs(record | {"calls":{}},rows,ids,0)
    for k in record["calls"]:
        with pytest.raises(ValueError):
            verify_inputs(record | {"calls":record["calls"] | {k:0}},rows,ids,24)
    with pytest.raises(ValueError):
        verify_inputs(record,rows,ids[::-1],24)
    with pytest.raises(ValueError):
        verify_inputs(record | {"input_order":"x"},rows,ids,24)


def test_partial_core_cannot_open_tests_or_create_a_release_in_reporting(tmp_path,monkeypatch):
    from experiments.shared_loop import validation
    from experiments.shared_loop.protocol import CORE
    monkeypatch.setattr(validation, "ROOT", tmp_path)
    for invalid in (("lag",),CORE[:3],CORE,("protect-sd-lora",),(*CORE,"now2"),(*CORE,"lag"),(),
                    (*CORE,"protect-sd-lora","single"),(*CORE[1:],"protect-sd-lora")):
        with pytest.raises(ValueError):
            validation.wave(invalid)
    for arms in (("now2",),("protect-sd-lora",*CORE[::-1]), (*CORE,"protect-sd-lora")):
        validation.wave(arms)
        with pytest.raises(FileNotFoundError):
            validation.lock(arms,create=False)
    assert not list(tmp_path.iterdir())

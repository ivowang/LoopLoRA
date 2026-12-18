"""Controls for the separate, read-only cache check on Ouro CRG checkpoints."""
import gzip
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from . import crg_native_replay as replay


def test_published_dynamic_receipts_offline(monkeypatch):
    from . import crg_receipts
    for var in ("REP_ROOT", "SCALE_RUN", "SCALE_STORE", "E1_INPUT_ROOT", "LOOPLORA_OURO_SNAPSHOT"):
        monkeypatch.delenv(var, raising=False)
    counts = crg_receipts.verify()
    # Regression against the archived observation. The audit itself allows differences.
    assert counts == dict(changed_text=0, changed_length=0, changed_reason=0,
                          changed_valid=0, changed_correct=0)


def test_verify_published_answers_and_weights(tmp_path, monkeypatch):
    archive = tmp_path/"records.zip"
    meta = tmp_path/"0060.json"
    meta.write_text(json.dumps({"sha256": "original"}))
    answer = {"id": 5, "prediction": "1", "correct": False}
    rows = {("mixed", 1000, "ab"): [answer.copy()]}
    with ZipFile(archive,"w") as records:
        records.write(meta, "train/mixed/0060.json")
        records.writestr("dev/mixed/0060/ab.jsonl.gz", gzip.compress(json.dumps(answer).encode()))
    monkeypatch.setattr(replay.original, "jobs", lambda: [("mixed", 1000, 60)])
    monkeypatch.setattr(replay.original, "locations", lambda *args: (meta,))
    monkeypatch.setattr(replay.original, "TASKS", ("ab",))
    with pytest.raises(ValueError, match="records.zip"):
        replay.verify_published(archive, rows)
    monkeypatch.setattr(replay, "PUBLISHED", replay.sha(archive))
    replay.verify_published(archive, rows)
    rows["mixed", 1000, "ab"][0]["prediction"] = "2"  # The score stays the same.
    with pytest.raises(ValueError, match="published answers"):
        replay.verify_published(archive, rows)
    meta.write_text(json.dumps({"sha256": "different"}))
    with pytest.raises(ValueError, match="published checkpoint"):
        replay.verify_published(archive, rows)


def test_crg_receipts_are_separate(tmp_path, monkeypatch):
    monkeypatch.setenv("REP_ROOT", str(tmp_path))
    p = replay.path_for(dict(arm="mixed", examples=1000, task="ab", kind="primary"))
    assert p == tmp_path/"diagnostics"/"ouro-crg-dynamic"/"mixed"/"1000"/"primary"/"ab"


def test_recover_original_row_order(monkeypatch):
    task = "ab"
    records = [dict(id=i) for i in range(3)]
    cap = replay.original.CAPS[task]
    monkeypatch.setattr(replay, "batches", lambda t:[([1,0],"short"),([2],"long")])
    tok = SimpleNamespace(decode=lambda ids, **kw:"".join(str(x) for x in ids if x))
    monkeypatch.setattr(replay.gen, "tokenizer", lambda:tok)
    monkeypatch.setattr(replay, "score_crg_example", lambda t,text,r:(bool(text),text=="9"))
    blocks = [["short",cap,[[0,0],[9,0]]], ["long",cap,[[2]*cap]]]
    items = replay.reconstruct(task,records,blocks)
    assert [row["prediction"] for row in items] == ["9","","2"*cap]
    assert [row["correct"] for row in items] == [True,False,False]
    assert [row["finish_reason"] for row in items] == ["stop","stop","length"]
    blocks[0][0] = "other"
    with pytest.raises(ValueError,match="Changed CRG batch"):
        replay.reconstruct(task,records,blocks)


def test_disclose_cancelling_score_changes():
    ref = [dict(id=i, correct=i%2==0, format_valid=True, prediction=str(i%2),
                finish_reason="stop", generated_tokens=2) for i in range(256)]
    items = [dict(x,token_ids=[3,0]) for x in ref]
    same = replay.comparison("mixed",1000,"model","ab",ref,items)
    assert same["original"] == same["native"] and same["native_token_ids"] != same["native"]
    for i in (4,5):
        items[i].update(correct=not ref[i]["correct"],prediction=str(1-i%2))
    stats = replay.comparison("mixed",1000,"model","ab",ref,items)
    assert stats["original"] != stats["native"]
    assert stats["native_correct"] == stats["original_correct"] == 128
    assert stats["changed_text"] == stats["changed_correct"] == 2
    assert stats["changed_length"] == stats["changed_reason"] == stats["changed_valid"] == 0

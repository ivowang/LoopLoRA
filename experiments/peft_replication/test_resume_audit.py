import json

import pytest
import torch

from . import resume_audit as audit


def test_state_fingerprint_preserves_tensor_bits_and_structure():
    x = torch.tensor([[1., -0.]])
    f = audit.state_hash
    assert f(x) == f(x.clone())
    assert f(x) != f(x.flatten())
    assert f(x) != f(x.double())
    assert f(x) != f(x.abs())
    assert f({"a": x, "b": 1}) == f({"b": 1, "a": x})
    assert f([x, 1]) != f([1, x])
    assert f([x, 1]) != f((x, 1))


def test_capture_rejects_wrong_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("REP_ROOT", str(tmp_path))
    arm, step = "mixed", audit.PAUSES["mixed"][0]
    src = audit.directory(audit.TAG, arm)/"resume"/f"{step:06d}.pt"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"committed")
    audit.write(audit.record(arm, step), {"restart": audit.sha(src)})
    src.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="during capture"):
        audit.retain(arm, step)
    dest = audit.state_file(arm, step)
    assert not dest.exists()
    src.write_bytes(b"committed")
    audit.retain(arm, step)
    assert not dest.samefile(src)
    src.unlink()
    audit.retain(arm, step)
    dest.write_bytes(b"changed")
    with pytest.raises(ValueError, match="preserved restart"):
        audit.retain(arm, step)


def test_no_replay_into_existing_training_root(tmp_path):
    file = tmp_path/"manifest.json"
    file.write_text("preserve")
    with pytest.raises(ValueError, match="empty scratch"):
        audit.prepare("mixed", tmp_path)
    assert file.read_text() == "preserve"


def test_archived_pause_checks_original_log_and_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("REP_ROOT", str(tmp_path))
    arm, step = "mixed", audit.PAUSES["mixed"][0]
    before = dict(step=step, signature="training", restart="snapshot",
                  stage=1, examples=271695, tokens=15803749)
    record = audit.record(arm, step)
    audit.write(record, before)
    tip = audit.archive()/f"{arm}-latest.json"
    audit.write(tip, dict(record=audit.sha(record), step=step, signature="training", sha256="snapshot"))
    prefix = json.dumps(dict(time="old", event="commit", **before)) + "\n"
    original = audit.archive()/f"{arm}.log"
    original.write_text(prefix)
    active = tmp_path/"logs"/f"{audit.TAG}-{arm}.log"
    active.parent.mkdir()
    resumed = dict(time="later", event="loading", tag=audit.TAG, arm=arm, start=step, gpu="6")
    active.write_text(prefix + json.dumps(resumed) + "\n")
    assert audit.archived_pause(arm, before)["loading"] == resumed
    original.write_text(prefix.replace("old", "bad"))
    with pytest.raises(ValueError, match="log prefix"):
        audit.archived_pause(arm, before)
    original.write_text(prefix)
    audit.write(tip, dict(step=step))
    with pytest.raises(ValueError, match="migration checkpoint"):
        audit.archived_pause(arm, before)


@pytest.mark.parametrize("gpu", ["0", "1", "2", "3"])
def test_front_cards_are_excluded(gpu, monkeypatch):
    monkeypatch.setattr(audit, "device", lambda: gpu)
    with pytest.raises(ValueError, match="4 to 7"):
        audit.replay("mixed")

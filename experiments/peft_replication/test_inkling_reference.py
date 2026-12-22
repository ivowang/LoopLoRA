"""Exercise the reference guards on CPU with no model weights."""
from types import SimpleNamespace
import pytest

from experiments.ouro_crg_full_sft.common import digest, lock, write
from . import inkling_reference as ref
from . import inkling_reference_check as verify


@pytest.mark.parametrize("devices", ["", "0,5", "4", "5,5", "4,5,6", "-1,4", "4,"])
def test_device_guard(monkeypatch, devices):
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", devices)
    with pytest.raises(ValueError, match="two distinct"):
        ref.devices()


def test_guard_and_release(monkeypatch, tmp_path):
    monkeypatch.setenv("REP_ROOT", str(tmp_path))
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,4")
    seen = []
    monkeypatch.setattr(ref, "idle", seen.append)
    with ref.reserve() as cards:
        assert cards == ["5","4"] and seen == ["4","5"]
        with pytest.raises(BlockingIOError), ref.reserve():
            pass
    with lock(tmp_path/"devices"/"5.lock"), pytest.raises(BlockingIOError), ref.reserve():
        pass
    with ref.reserve():
        pass


def test_strict_comparisons():
    ref.same_calibration({"passes":{2:3}, "seconds":4}, {"passes":{"2":3}, "seconds":7})
    with pytest.raises(ValueError, match="Fisher"):
        ref.same_calibration({"trace_sum":1.}, {"trace_sum":1.+1e-12})
    ref.same_tokens([[3,5]], [[3,5]], "task", 4)
    for changed in ([[3,6]], [[3]], [[3,5,1]]):
        with pytest.raises(ValueError, match="Token mismatch"):
            ref.same_tokens([[3,5]], changed, "task", 4)
    with pytest.raises(ValueError, match="size"):
        ref.same_tokens([[3,5]], [], "task", 4)


@pytest.mark.parametrize("key", ["gradients", "parameters", "optimizer"])
def test_two_successful_replays_can_disagree(key):
    hashes = dict(gradients="3"*64, parameters="4"*64, optimizer="5"*64)
    a = dict(step_hashes=[hashes,hashes], steps=2)
    b = dict(step_hashes=[hashes,dict(hashes)], steps=2)
    verify.match_steps(a, b, 2)
    with pytest.raises(ValueError, match="Incomplete"):
        verify.match_steps(a, b, 3)
    b["step_hashes"][1][key] = "f"*64
    with pytest.raises(ValueError, match=f"Different {key} at step 2"):
        verify.match_steps(a, b, 2)


def test_no_training_outside_first_budget():
    with pytest.raises(ValueError, match="Invalid reference"):
        ref.run("inkling-trace", "train", "cl002", 2000)
    with pytest.raises(ValueError, match="Invalid reference"):
        ref.run("inkling-trace", "generate", "mixed", 1000, compact=True)


def test_capture_around_clipping():
    import torch
    from .resume_audit import state_hash
    class Model:
        def __init__(self):
            self.params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(48)]
            self.opt = torch.optim.AdamW(self.params)
        def update(self, examples):
            for p in self.params:
                p.grad = torch.ones_like(p)
            torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
            self.opt.step()
            return 12
    model = Model()
    original = torch.nn.utils.clip_grad_norm_
    result, proof = ref.observed_update(model, [])
    assert result == 12 and torch.nn.utils.clip_grad_norm_ is original
    assert proof["gradients"] == state_hash([torch.ones(2) for _ in range(48)])
    assert proof["gradients"] != state_hash([p.grad for p in model.params])
    control = Model()
    control.update([])
    assert proof["parameters"] == state_hash(control.params)
    assert proof["optimizer"] == state_hash(control.opt.state_dict())


def test_reference_checks_every_update(monkeypatch, tmp_path):
    batch = [(0,0)]
    schedule = SimpleNamespace(batches=[batch], ends={})
    class Optimizer:
        opt = None
        def activate(self):
            self.stage = 1
            self.params = ["p"]
            self.opt = SimpleNamespace(state={"p":{"step":1}})
            return "init"
        def update(self, examples):
            assert examples == ["example"]
            return dict(ce=1.25, tokens=2, micro=1)
        def snapshot(self):
            return dict(weights="factors")
    monkeypatch.setattr(ref.engine, "train_data", lambda *a:[["example"]])
    monkeypatch.setattr(ref, "observed_update", lambda model, rows:(model.update(rows), {}))
    monkeypatch.setattr(ref.engine, "Engine", lambda *a:Optimizer())
    monkeypatch.setattr(ref.engine, "hashes", lambda w:[w])
    monkeypatch.setattr(ref, "prepared", lambda *a:(schedule, None))
    monkeypatch.setattr(ref, "directory", lambda *a:tmp_path)
    update = dict(g=1, batch=digest(batch), init="init", ce=1.25, tokens=2, micro=1)
    rec = dict(examples=1000, step=1, optimizer_step=1, stage=1, updates=[update], branches=["factors"])
    path = tmp_path/"records"/"000001.json"
    write(path, rec)
    result = ref.training(None, "inkling-trace", "mixed", rec)
    assert result["updates_sha256"] == digest([update]) and result["steps"] == 1
    update["ce"] += 1e-9
    write(path, rec)
    with pytest.raises(ValueError, match="update mismatch"):
        ref.training(None, "inkling-trace", "mixed", rec)

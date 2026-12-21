"""Exercise argument and isolation rules with synthetic receipts and no model."""
import pytest
from . import serial


@pytest.fixture
def trials(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("REP_ROOT", str(tmp_path))
    monkeypatch.setattr(serial, "dependencies", lambda *a, **kw: "unit-test")
    commands = []
    available = {"mixed":{1000:dict(examples=1000,model="mixed")}}
    def child(fd, name, label, tag, *args):
        commands.append((name,tag,*args))
        if name in ("inkling", "ouro_native"):
            arm = args[0] if name=="inkling" else tag
            n = int(arm[2:])*1000
            available[arm] = {n:dict(examples=n,model=arm)}
    def receipt(path):
        return dict(source={"model":path.parents[2].name},rows_sha256=path.name, texts=path.name)
    monkeypatch.setattr(serial, "run_child", child)
    monkeypatch.setattr(serial, "chain", lambda tag,arm,**kw:available.get(arm,{}))
    monkeypatch.setattr(serial, "read", receipt)
    return commands


def test_separate_arms(trials):
    tag = "inkling-crg"
    serial.run(tag,[1000,2000],"available")
    assert trials == [
        ("inkling",tag,"cl001"),
        ("inkling_decode",tag,"--budget","1000","--arm","both","--mode","primary"),
        ("inkling_decode",tag,"--budget","1000","--arm","both","--mode","replay"),
        ("inkling",tag,"cl002"),
        ("inkling_decode",tag,"--budget","2000","--arm","cl","--mode","primary"),
        ("inkling_decode",tag,"--budget","2000","--arm","cl","--mode","replay")]
    serial.run(tag,[1000],"both")
    assert len(trials) == 8 and trials[-2:] == trials[1:3]


def test_only_native_ouro_trials(trials):
    from .ouro_native import prepare
    with pytest.raises(ValueError, match="native Ouro"):
        serial.run("ouro-trace", [1000], "both")
    prepare()
    with pytest.raises(ValueError, match="native Ouro"):
        serial.run("ouro-trace", [1000], "cl")
    with pytest.raises(ValueError, match="native Ouro"):
        serial.run("ouro-trace", [1000], "mixed")
    serial.run("ouro-trace", [1000, 2000], "available", archived=True)
    for i,n in enumerate([1000, 2000]):
        select = "both" if n == 1000 else "cl"
        assert trials[3*i:3*i+3] == [
            ("ouro_native", f"cl{n//1000:03}", "--archived"),
            ("native_decode", "--budget", str(n), "--arm", select, "--mode", "primary", "--archived"),
            ("native_decode", "--budget", str(n), "--arm", select, "--mode", "replay", "--archived")]


def test_guards(trials, monkeypatch):
    tag = "inkling-trace"
    for budgets in ([1000,1000],[1100],[]):
        with pytest.raises(ValueError,match="budget list"):
            serial.run(tag,budgets,"none")
    assert not trials
    with pytest.raises(ValueError,match="Missing mixed"):
        serial.run(tag,[2000],"both")
    assert trials == [("inkling",tag,"cl002")]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    with pytest.raises(ValueError,match="physical GPU"):
        serial.run(tag,[1000],"cl")


def test_device_occupied(monkeypatch):
    for apps,used in (("9876","12"),("","500")):
        monkeypatch.setattr(serial.subprocess,"check_output",
                            lambda cmd, text: apps if "compute-apps" in cmd[-1] else used)
        with pytest.raises(ValueError,match="in use"):
            serial.idle("0")


def test_inconsistent_receipts(trials, monkeypatch):
    monkeypatch.setattr(serial,"read",lambda path:dict(source={"model":path.parents[2].name},
                                                     rows_sha256=path.parent.name))
    with pytest.raises(ValueError,match="Unpaired generation"):
        serial.run("inkling-trace",[1000],"both")


def test_trace_child_keeps_device_and_log_locks(tmp_path,monkeypatch):
    """Use a tiny CPU child, not the training module, to test descriptor inheritance."""
    import fcntl
    monkeypatch.setenv("REP_ROOT",str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","4")
    monkeypatch.setenv("CUDA_DEVICE_ORDER","PCI_BUS_ID")
    monkeypatch.setenv("PYTHONPATH",str(tmp_path))
    monkeypatch.setattr(serial,"idle",lambda gpu:None)
    monkeypatch.setattr(serial,"__package__","fixture_child")
    module = tmp_path/"fixture_child"
    module.mkdir()
    (module/"__init__.py").write_text("")
    (module/"trace_decode.py").write_text("""
import os,sys,fcntl
fd = int(sys.argv[1])
assert os.fstat(fd).st_ino == os.stat(sys.argv[2]).st_ino
fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
with open(sys.argv[3],"a") as other:
    try:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("another decoder could interleave output")
fcntl.flock(sys.stdout,fcntl.LOCK_EX | fcntl.LOCK_NB)
print("inherited")
""")
    mutex=tmp_path/"device.lock"
    output=tmp_path/"logs"/"test.log"
    with mutex.open("a") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX | fcntl.LOCK_NB)
        serial.run_child(fp.fileno(),"trace_decode","test",str(fp.fileno()),str(mutex),str(output))
    assert output.read_text().strip()=="inherited"
    with output.open("a") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_mixed_only_while_serial_training(trials, monkeypatch):
    tag = "inkling-trace"
    log_names = []
    child = serial.run_child
    def capture(fd, name, label, *args):
        log_names.append(label)
        child(fd, name, label, *args)
    monkeypatch.setattr(serial, "run_child", capture)
    with serial.lock(serial.directory(tag, "cl001")/"trial.lock"):
        serial.run(tag, [1000], "mixed", archived=True)
    assert trials == [("trace_decode",tag,"--budget","1000","--arm","mixed","--mode",kind)
                      for kind in ("primary","replay")]
    assert log_names == ["ink-decode-inkling-trace-cl001"]*2
    with pytest.raises(ValueError, match="Missing mixed"):
        serial.run(tag, [2000], "mixed")
    assert len(trials) == 2
    serial.run(tag, [1000], "both")
    assert trials[2] == ("inkling",tag,"cl001")
    assert log_names[-2:] == log_names[:2]


def test_trace_uses_dedicated_vocabulary_placement(trials):
    serial.run("inkling-trace", [1000], "both")
    assert [e[0] for e in trials] == ["inkling", "trace_decode", "trace_decode"]
    assert [e[-1] for e in trials[1:]] == ["primary", "replay"]


def test_memory_receipts_are_run_specific(monkeypatch, tmp_path):
    from . import trace_decode as m
    from types import SimpleNamespace
    import sys
    monkeypatch.setitem(sys.modules, "accelerate", SimpleNamespace(__version__="1.13.0"))
    from experiments.ouro_crg_full_sft.common import write
    home = tmp_path / "primary"
    source = dict(tag=m.TAG, arm="mixed", budget=1000, kind="primary", model="one")
    monkeypatch.setattr(m.decoder, "bind", lambda tag: {"decoder": "fixed"})
    signature = m.placement("mixed", 1000, "one", "primary")
    write(home/"evidence"/"placement.json", signature)
    m.verify_placement(home, source)
    for name, v in dict(tag="inkling-crg", arm="cl001", budget=2000, kind="replay", model="two").items():
        with pytest.raises(ValueError, match="memory configuration"):
            m.verify_placement(home, dict(source, **{name: v}))
    write(home/"evidence"/"placement.json", dict(signature, host=[]))
    with pytest.raises(ValueError, match="memory configuration"):
        m.verify_placement(home, source)


def test_reject_unstaged_block(tmp_path, monkeypatch):
    from . import trace_decode as m
    from types import SimpleNamespace
    import sys
    monkeypatch.setitem(sys.modules, "accelerate", SimpleNamespace(__version__="1.13.0"))
    monkeypatch.setattr(m, "output", lambda *args: tmp_path)
    block = tmp_path/"blocks"/"C-STANCE"/"0000.json.gz"
    block.parent.mkdir(parents=True)
    block.write_bytes(b"prior")
    with pytest.raises(ValueError, match="Cannot mix"):
        m.staged_prepare(m.TAG, "mixed", 1000, {"model":"one"}, False)


def test_trace_log_uses_only_blocks_from_this_staged_load():
    import json
    from .trace_provenance import TAG, logged_batches
    a = dict(tag=TAG, arm="mixed", n=1000, kind="primary")
    start = dict(event="load_evaluation", **a)
    verify = dict(event="inkling_storage_verified", state_sha256="weights", checked=693, expanded=40)
    marker = dict(event="staged_vocabulary", identity="placement", **a)
    def part(i, s):
        return dict(event="generated", task="FOMC", part=i, seconds=s)
    def collect(*lines):
        return logged_batches(map(json.dumps, lines), "mixed", 1000, "primary", "placement", "weights")
    events = collect(start, verify, part(0, 1), start, verify, marker, part(0, 2),
                     start, verify, part(1, 3), dict(start, arm="cl001"), verify, marker, part(2, 4))
    assert events == {("FOMC", 0): part(0, 2)}
    with pytest.raises(ValueError, match="context"):
        collect(start, marker, part(0, 1))
    with pytest.raises(ValueError, match="context"):
        collect(start, verify, dict(marker, identity="another"), part(0, 1))
    with pytest.raises(ValueError, match="Duplicate"):
        collect(start, verify, marker, part(0, 1), start, verify, marker, part(0, 2))


def test_paired_trace_report_requires_generation_log(monkeypatch, tmp_path):
    from .trace_provenance import receipt
    monkeypatch.setenv("REP_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="Missing TRACE generation log"):
        receipt("mixed", 1000, "primary")

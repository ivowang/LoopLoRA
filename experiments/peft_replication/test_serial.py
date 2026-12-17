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
        if name == "inkling":
            arm, = args
            n = int(arm[2:])*1000
            available[arm] = {n:dict(examples=n,model=arm)}
    def receipt(path):
        return dict(source={"model":path.parents[2].name},rows_sha256=path.name)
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


def test_child_keeps_device_lock(tmp_path,monkeypatch):
    """Use a tiny CPU child, not the training module, to test descriptor inheritance."""
    import fcntl
    monkeypatch.setenv("REP_ROOT",str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","0")
    monkeypatch.setenv("CUDA_DEVICE_ORDER","PCI_BUS_ID")
    monkeypatch.setenv("PYTHONPATH",str(tmp_path))
    monkeypatch.setattr(serial,"idle",lambda gpu:None)
    monkeypatch.setattr(serial,"__package__","fixture_child")
    module = tmp_path/"fixture_child"
    module.mkdir()
    (module/"__init__.py").write_text("")
    (module/"check.py").write_text("""
import os,sys,fcntl
fd = int(sys.argv[1])
assert os.fstat(fd).st_ino == os.stat(sys.argv[2]).st_ino
fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
print("inherited")
""")
    mutex=tmp_path/"device.lock"
    with mutex.open("a") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX | fcntl.LOCK_NB)
        serial.run_child(fp.fileno(),"check","test",str(fp.fileno()),str(mutex))
    assert (tmp_path/"logs"/"test.log").read_text().strip()=="inherited"

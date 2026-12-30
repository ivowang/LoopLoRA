"""Exercise the frozen export in a disposable directory. No torch or GPU needed."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from experiments.motivation_handoff import prepare

ROOT = Path(__file__).resolve().parents[1]
REF = "b861352f560c14cd3a9341646d3663e24578ef7e"
STUDY = Path("experiments/inflora_scaling")


def blob(name):
    return subprocess.check_output(["git", "show", f"{REF}:{STUDY / name}"], cwd=ROOT)


@pytest.fixture(scope="module")
def fresh():
    if subprocess.run(["git", "cat-file", "-e", REF], cwd=ROOT).returncode:
        pytest.skip("Requires the fetched motivation commit")
    with tempfile.TemporaryDirectory() as parent:
        path = Path(parent) / "copy"
        prepare.export(path)
        yield path


def test_reproduction_has_no_old_runs(fresh):
    assert prepare.REF == REF
    for name in ("preflight/ouro-crg", "preflight/inkling-trace", "evidence", "records",
                 "plain/evidence", "plain/records", "extra/recovered.csv", "diagonal/records"):
        assert not (fresh / STUDY / name).exists()
    assert not (fresh / "docs/motivation/tables").exists()
    assert (fresh / "experiments/peft_replication/report").is_symlink()
    for f in ("engine.py", "train.py", "merge.py", "preflight.py", "evaluate.py",
              "controls/ouro-crg.csv", "preflight/decoder.json"):
        assert (fresh / STUDY / f).read_bytes() == blob(f)
    with pytest.raises(FileExistsError):
        prepare.export(fresh)


def test_failure_leaves_no_partial_run(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "REF", "missing-ref-for-negative-test")
    with pytest.raises(subprocess.CalledProcessError):
        prepare.export(tmp_path / "unpacked")
    assert not list(tmp_path.iterdir())


def test_whole_copy_is_pinned(fresh):
    removed = ("evidence", "records", "diagonal/evidence", "diagonal/records", "extra/evidence",
               "extra/records", "extra/recovered.csv", "plain/evidence", "plain/records",
               "preflight/ouro-crg", "preflight/ouro-trace", "preflight/inkling-crg", "preflight/inkling-trace")
    excluded = {STUDY / f for f in removed}
    excluded.update(Path("docs/motivation") / x for x in ("tables", "exposure", "task-count", "figures"))
    original = {}
    for line in subprocess.check_output(["git", "ls-tree", "-rz", REF], cwd=ROOT).split(b"\0"):
        if not line:
            continue
        info, name = line.decode().split("\t")
        rel = Path(name)
        if rel not in excluded and excluded.isdisjoint(rel.parents):
            original[rel] = info.split()[2]
    files = {p.relative_to(fresh) for p in fresh.rglob("*") if p.is_file() or p.is_symlink()}
    assert files == original.keys()
    changed = set()
    for rel in files:
        p = fresh / rel
        assert p.exists()
        raw = os.readlink(p).encode() if p.is_symlink() else p.read_bytes()
        if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != original[rel]:
            changed.add(rel)
    assert changed == {STUDY / name for name in ("protocol.py", "ledger.py", "test_protocol.py",
                                                 "extra/sources.json", "plain/sources.json")}


def test_host_allocation_is_local_and_exclusive(fresh):
    subprocess.run([sys.executable, "-BS", "-c", """
import os
from experiments.inflora_scaling.protocol import device
for pci in ('PCI_BUS_ID', 'FASTEST_FIRST'):
    os.environ['CUDA_DEVICE_ORDER'] = pci
    for gpu in (*'012345678', '', '0,1', '00', '3,4', '-1'):
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu
        if pci == 'PCI_BUS_ID' and gpu in tuple('0123'):
            assert device() == gpu
        else:
            try: device()
            except ValueError: continue
            raise AssertionError((gpu, pci))
"""], check=True, cwd=fresh, env={**os.environ, "PYTHONPATH": ""})
    for file in ("protocol.py", "ledger.py"):
        old = blob(file).decode()
        expected = old.replace('tuple("4567")', 'tuple("0123")').replace("from 4, 5, 6, 7", "from 0, 1, 2, 3")
        assert expected != old
        assert (fresh / STUDY / file).read_text() == expected


def test_new_receipts_use_current_source_hashes(fresh):
    extra = json.loads(blob("extra/sources.json"))
    extra["ledger.py"] = hashlib.sha256((fresh / STUDY / "ledger.py").read_bytes()).hexdigest()
    assert extra == json.loads((fresh / STUDY / "extra/sources.json").read_text())
    plain = json.loads(blob("plain/sources.json"))
    plain["shared"] = hashlib.sha256(json.dumps(extra, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert plain == json.loads((fresh / STUDY / "plain/sources.json").read_text())


@pytest.mark.parametrize("op,tag,device", [
    ("preflight", "ouro-crg", "4"), ("inflora", "ouro-trace", "0,1"),
    ("plain", "inkling-crg", "0"), ("verify", "inkling-trace", "0"),
    ("inflora", "ouro-crg", ""), ("verify", "missing-tag", ""),
])
def test_bad_request_fails_before_loading_torch(op, tag, device, tmp_path):
    script = ROOT / "experiments/motivation_handoff/run.sh"
    job = subprocess.run(["bash", script, op, tag, device], env={**os.environ, "WORK": str(tmp_path)})
    assert job.returncode == 64
    assert not list(tmp_path.iterdir())


def test_refuse_index_mismatch_before_cuda(tmp_path):
    script = ROOT / "experiments/motivation_handoff/run.sh"
    (tmp_path / "reproduction").mkdir()
    fake = tmp_path / "nvidia-smi"
    fake.write_text("""#!/bin/bash
if [[ "$*" == *index,pci.bus_id* ]]; then
    printf '1, 00000000:51:00.0\\n0, 00000000:56:00.0\\n'
fi
""")
    fake.chmod(0o700)
    py = tmp_path / "venv-ouro/bin/python"
    py.parent.mkdir(parents=True)
    py.write_text('#!/bin/bash\ntouch "$HOME/invoked"\nexit 1\n')
    py.chmod(0o700)
    job = subprocess.run(["bash", script, "preflight", "ouro-crg", "0"], env={
        **os.environ, "WORK": str(tmp_path), "HOME": str(tmp_path), "PATH": f"{tmp_path}:{os.environ['PATH']}"})
    assert job.returncode and not (tmp_path / "invoked").exists()


def test_compare_generated_rows():
    from experiments.motivation_handoff.compare import changes
    ref = [{"id": str(i), "token_ids": [i], "finish_reason": "stop",
            "generated_tokens": 1, "prediction": "yes"} for i in range(3)]
    new = [dict(ref[0], token_ids=[9]), dict(ref[1], prediction="no"),
           dict(ref[2], finish_reason="length")]
    assert changes(ref, new) == dict(rows=3, changed_tokens=1, changed_text=1, changed_stop=1,
                                     changed_any=3)
    hashed = [dict(id="x", prediction="y", token_ids_sha256="0"*64,
                   finish_reason="stop", generated_tokens=1)]
    assert changes(hashed, [dict(hashed[0], token_ids_sha256="1"*64)])["changed_tokens"] == 1
    with pytest.raises(ValueError):
        changes(ref, new[::-1])
    with pytest.raises(ValueError):
        changes(ref, new[1:])
    with pytest.raises(ValueError):
        changes(ref, [dict(x, token_ids=None) for x in new])


@pytest.mark.parametrize("arm,budget,tag", [
    ("plain", "1000", "inkling-trace"), ("mixed", "512000", "ouro-crg"),
    ("other", "1000", "ouro-crg"), ("inflora", "1000", "unknown")
])
def test_no_out_of_scope_checkpoint(arm, budget, tag, tmp_path):
    script = ROOT / "experiments/motivation_handoff/run.sh"
    job = subprocess.run(["bash", script, "checkpoint", tag, "0", arm, budget],
                         env={**os.environ, "WORK": str(tmp_path)})
    assert job.returncode == 64
    assert not list(tmp_path.iterdir())


def test_old_vs_new_projection_is_explicit_and_bound():
    from experiments.motivation_handoff.compare import replay_binding
    spec = {"proof": "0"*64, "projection": None}
    env = {"gpu": "1", "uuid": "abc", "torch": "2.14.0+cu130"}
    first = "a"*64
    other = "b"*64
    assert replay_binding(spec, first, env)[1] is None
    spec["projection"] = first
    a, same = replay_binding(spec, first, env)
    assert same is True
    b, same = replay_binding(spec, other, env)
    assert same is False
    c, _ = replay_binding(spec, first, dict(env, uuid="def"))
    assert len({a, b, c}) == 3


def test_archive_checks_files_and_links(tmp_path):
    from experiments.motivation_handoff.archive import compare_export
    (tmp_path / "source").write_text("abc")
    (tmp_path / "link").symlink_to("source")
    def blob_id(data):
        return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    expected = {Path("source"): ("100644", blob_id(b"abc")), Path("link"): ("120000", blob_id(b"source"))}
    assert compare_export(tmp_path, expected) == 2
    (tmp_path / "extra").write_text("")
    with pytest.raises(ValueError, match="paths"):
        compare_export(tmp_path, expected)
    (tmp_path / "extra").unlink()
    (tmp_path / "source").write_text("abcd")
    with pytest.raises(ValueError, match="source"):
        compare_export(tmp_path, expected)
    (tmp_path / "source").write_text("abc")
    (tmp_path / "link").unlink()
    (tmp_path / "link").write_text("source")
    with pytest.raises(ValueError, match="link"):
        compare_export(tmp_path, expected)


def test_history_summary_requires_correct_budget_and_means(fresh):
    from experiments.motivation_handoff.archive import history, pinned
    rows = history(lambda path: pinned(path))
    assert len(rows["exposure"]) == 36 and len(rows["task-count"]) == 50
    assert len(rows["tasks"]) == 324
    last = next(x for x in rows["exposure"] if x["tag"] == "ouro-crg" and x["budget"] == "256000")
    assert float(last["plain_final"]) == 25.9375
    def wrong(path):
        raw = pinned(path)
        if str(path).endswith("/means.csv"):
            return raw.replace("18.4375", "18.5375", 1)
        return raw
    with pytest.raises(ValueError, match="Macro"):
        history(wrong)

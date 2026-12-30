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


def test_task_count_view_covers_only_matched_seen_tasks(fresh):
    from experiments.motivation_handoff.archive import history, pinned
    rows = history()["prefix-tasks"]
    assert len(rows) == 275 and all(int(x["position"]) <= int(x["k"]) for x in rows)
    assert len({(x["budget"], x["k"], x["position"]) for x in rows}) == 275
    assert all(x["inflora_current"] == x["inflora_immediate"]
               for x in rows if x["position"] == x["k"])
    assert all(x["plain_current"] == x["plain_final"] for x in rows if x["k"] == "10")
    def mispair(path):
        raw = pinned(path)
        if str(path).endswith("ouro-crg/tasks.csv"):
            # Alter just one link, leaving the score and all averages intact.
            lines = raw.splitlines()
            i = next(i for i, r in enumerate(lines) if r.startswith("ouro-crg,4000,2,"))
            row = lines[i].split(",")
            row[lines[0].split(",").index("plain_immediate_model")] = "0" * 64
            lines[i] = ",".join(row)
            return "\n".join(lines)
        return raw
    with pytest.raises(ValueError, match="Stage link"):
        history(mispair)


def test_gallery_is_unmodified_original_material(fresh, tmp_path):
    from experiments.motivation_handoff.archive import gallery
    gallery(tmp_path, check=False)
    assert len(list(tmp_path.rglob("*.png"))) == 6
    gallery(tmp_path, check=True)
    next(tmp_path.rglob("*.png")).write_bytes(b"")
    with pytest.raises(ValueError, match="Figure"):
        gallery(tmp_path, check=True)


def test_paired_updates_compare_all_training_inputs():
    from experiments.motivation_handoff.training import compare_updates, normalize
    a = dict(step=1, examples=17, grad_norm=0.2, tokens=53, batch='b'*64, ce=2., penalty=0.)
    b = dict(g=1, rows=17, norm=0.2, tokens=53, batch='b'*64, ce=2., micro=1)
    assert normalize(a, 1) == normalize(b, 1)
    left = [normalize(a, 1)]
    right = [normalize(dict(b, ce=2.5), 1)]
    result = compare_updates(left, right)
    assert result['max_step_ce_gap'] == 0.5 and result['tokens'] == 53
    for alter in (dict(tokens=52), dict(rows=16), dict(batch='a'*64), dict(micro=2)):
        with pytest.raises(ValueError, match='data or optimizer schedule'):
            compare_updates(left, [normalize(dict(b, **alter), 1)])
    with pytest.raises(ValueError):
        compare_updates(left, [])
    with pytest.raises(ValueError):
        normalize(dict(a, penalty=0.01), 1)
    with pytest.raises(ValueError):
        normalize(dict(a, ce=float("nan")), 1)
    with pytest.raises(ValueError):
        compare_updates(left, [normalize(a, 2)])


def test_committed_record_rejects_partial_or_stale_update(tmp_path):
    from experiments.motivation_handoff.training import committed
    f = tmp_path / "000001.json"
    row = dict(signature="one", parent="two", step=1, updates=[dict(g=1)])
    f.write_text(json.dumps(row))
    assert committed(f, "one", "two")[0] == row
    for key, value in (("signature","stale"),("parent","stale"),("step",0),("updates",[])):
        f.write_text(json.dumps(dict(row, **{key:value})))
        with pytest.raises(ValueError):
            committed(f, "one", "two")


def test_mixed_training_uses_only_valid_tags_and_devices(tmp_path):
    for args in (["mixed", "unknown", "3"], ["mixed", "ouro-crg", "4"],
                 ["mixed", "ouro-crg", "3", "256000"]):
        job = subprocess.run(["bash", ROOT / "experiments/motivation_handoff/run.sh", *args],
                             env={**os.environ, "WORK": str(tmp_path)})
        assert job.returncode == 64
    assert not list(tmp_path.iterdir())


def test_private_tracking_omits_examples_and_uses_stable_steps():
    from experiments.motivation_handoff.tracking import loss_series
    row = dict(g=1, tokens=18, rows=2, stage=1, norm=0.2, ce=2.1, micro=1, batch="a"*64,
               prompt="never share", prediction="output")
    stream = loss_series([dict(row, ce=2.)], [row])
    assert list(stream) == ['step-1']
    point = stream['step-1']
    assert point['train/ce'] == 2.1 and point['source/ce'] == 2.
    assert all(type(v) in (int,float) for v in point.values())
    assert 'prompt' not in str(stream) and 'output' not in str(stream)
    with pytest.raises(ValueError):
        loss_series([row], [dict(row, tokens=19)])


def test_native_placement_has_separate_root(tmp_path):
    from experiments.motivation_handoff.compare import reply_dir
    assert reply_dir(tmp_path, "ouro-trace", "mixed", 1000) == tmp_path
    assert reply_dir(tmp_path, "inkling-crg", "inflora", 256000) == tmp_path
    assert reply_dir(tmp_path, "inkling-trace", "inflora", 1000) == (
        tmp_path / 'native/eval/inkling-trace/inflora/1000/replay')


def test_repeat_compares_tensors_and_each_optimizer_step():
    from experiments.motivation_handoff.training import compare_repeat
    u = dict(g=1, stage=1, batch="e"*64, rows=16, tokens=18, micro=1, norm=0.2, ce=0.5)
    x = dict(schedule="a", units=[[1, 1]], model="a"*64, factors="f"*64, updates=[u], links=["e"])
    p = compare_repeat(x, dict(x, links=["f"], model="b"*64))
    assert p["same_tensors"] and not p["same_file"] and p["same_optimizer_updates"]
    changed = compare_repeat(x, dict(x, factors="d"*64, model="c"*64, updates=[dict(u, norm=0.25)]))
    assert not changed["same_tensors"] and not changed["same_optimizer_updates"]
    with pytest.raises(ValueError):
        compare_repeat(x, dict(x, units=[[1, 2]]))


def test_raw_score_requires_ids_answers_and_replay(tmp_path):
    import gzip
    from experiments.motivation_handoff.compare import digest
    from experiments.motivation_handoff.report import answers
    rows = [dict(id="a", prediction=" yes", token_ids=[1], generated_tokens=1, finish_reason="stop")]
    score = dict(task="task", model="m", ids=digest(["a"]), responses=digest(rows), rows=1,
                 texts=digest([" yes"]), score=50)
    for name in ("primary", "replay"):
        path = tmp_path / name
        path.mkdir()
        f = path / "task.jsonl.gz"
        f.write_bytes(gzip.compress((json.dumps(rows[0])+"\n").encode()))
        meta = dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(), rows_sha256=score["responses"],
                    source=dict(model="m", task="task", kind=name), score=0.5, rows=1, texts=score["texts"])
        (path / "task.json").write_text(json.dumps(meta))
        score[name] = digest(meta)
    assert answers(tmp_path, score) == rows
    for key in ("ids", "model", "primary", "texts", "responses", "replay"):
        with pytest.raises(ValueError):
            answers(tmp_path, dict(score, **{key:"wrong"}))
    with pytest.raises(ValueError):
        answers(tmp_path, dict(score, score=100))
    (tmp_path / "replay/task.jsonl.gz").write_bytes(b"not the same")
    with pytest.raises(ValueError):
        answers(tmp_path, score)


def test_panel_uses_task_weights_and_skips_unmeasured_cells():
    from experiments.motivation_handoff.report import aggregate
    def item(task, n, score):
        return dict(tag="ouro-trace", arm="mixed", budget=256000, task=task,
                    rows=n, historical=score, fixed=score+3, trained=None, historical_i=None, trained_i=None,
                    fixed_token_rows=3, fixed_text_rows=1, fixed_stop_rows=0, trained_token_rows=None,
                    trained_text_rows=None, trained_stop_rows=None)
    rows = [item("large", 256, 40.), item("small", 41, 60.)]
    result = aggregate(rows)
    assert result["historical"] == 50 and result["fixed_gap"] == 3
    assert result["trained"] is None and result["trained_gap"] is None
    assert result["rows"] == 297 and result["fixed_token_rows"] == 6
    with pytest.raises(ValueError):
        aggregate([rows[0], dict(rows[1], trained=9)])
    with pytest.raises(ValueError):
        aggregate(rows + rows)


def test_tracking_keeps_score_groups_and_missing_values_separate():
    from experiments.motivation_handoff.tracking import score_series
    x = dict(tag="inkling-crg", arm="mixed", task="one", budget=1000, historical_i=None,
             trained_i=None, historical=32, fixed=33, trained=35)
    y = dict(x, budget=256000, historical=46, fixed=45, trained=None)
    curve = score_series([x, y])
    assert set(curve) == {"step-1"}
    assert curve["step-1"]["mixed_1k/trained"] == 35
    assert curve["step-1"]["mixed_256k/fixed"] == 45
    assert "mixed_256k/trained" not in curve["step-1"]
    assert not any(k.endswith("_i") for k in curve["step-1"])
    with pytest.raises(ValueError):
        score_series([x, x])
    with pytest.raises(ValueError):
        score_series([x, dict(y, task="wrong")])


def test_training_audit_does_not_accept_unknown_runs(tmp_path):
    path = ROOT / "experiments/motivation_handoff/verify-training.sh"
    for args in (["ouro-trace","plain"], ["other","mixed"], ["ouro-crg","bogus"]):
        r = subprocess.run(["bash", path, *args], env={**os.environ, "WORK": str(tmp_path)})
        assert r.returncode == 64
    assert not list(tmp_path.iterdir())


def test_first_calibration_overlap_ignores_basis_sign_and_rotation():
    torch = pytest.importorskip("torch")
    from experiments.motivation_handoff.numerics import overlap
    x = torch.eye(3)[:2]
    assert overlap(x, -x.flip(0)) == pytest.approx(1.)
    assert overlap(x, torch.eye(3)[1:]) == pytest.approx(.5)
    with pytest.raises(ValueError):
        overlap(x, torch.zeros_like(x))
    with pytest.raises(ValueError):
        overlap(x, x[:1])


def test_direct_qv_loading_uses_native_tensor_names_and_order():
    torch = pytest.importorskip("torch")
    from experiments.motivation_handoff.projections import merged, targets
    assert list(targets("ouro"))[:2] == [
        ("core.0.q_proj", "model.layers.0.self_attn.q_proj.weight"),
        ("core.0.v_proj", "model.layers.0.self_attn.v_proj.weight")]
    assert list(targets("inkling"))[-2:] == [
        ("core.17.q_proj", "model.llm.layers.17.attn.wq_du.weight"),
        ("core.17.v_proj", "model.llm.layers.17.attn.wv_dv.weight")]
    base = torch.eye(2, dtype=torch.bfloat16)
    a, b = torch.tensor([[1., 0.]]), torch.tensor([[0.], [3.]])
    x = merged(base, {"updates": [(a, b), (a, b)]}, "inflora", 2)
    y = merged(base, {"all": {"branches": [{"a": a, "b": b}]}}, "plain", 2)
    assert x.tolist() == [[1., 0.], [6., 1.]] and x.dtype == base.dtype
    assert y.tolist() == [[1., 0.], [3., 1.]] and torch.equal(base, torch.eye(2))
    with pytest.raises(ValueError, match="branch count"):
        merged(base, {"updates": [(a, b)]}, "inflora", 2)


def test_choice_diagnostic_does_not_trim_or_expose_other_text():
    from experiments.motivation_handoff.report import choice_counts
    rows = [{"prediction": t} for t in ("A", "B", "B", "B ", "C", "sensitive text")]
    assert choice_counts(rows) == {"A": 1, "B": 2, "C": 1, "D": 0, "other": 2}


def test_schedule_comparison_checks_all_updates_and_cuts(tmp_path):
    from experiments.motivation_handoff.compare import digest
    from experiments.motivation_handoff.plans import plan_receipt
    batches = [[[0, 1]], [[1,1],[0,2]]]
    f = tmp_path / "000002.json"
    row = dict(step=2,examples=3,updates=[dict(g=i,batch=digest(x),tokens=i*10)
                                         for i,x in enumerate(batches,1)])
    f.write_text(json.dumps(row))
    proof = plan_receipt("ouro-crg","mixed",2,3,batches,[f])
    assert (proof["steps"],proof["examples"],proof["tokens"]) == (2,3,30)
    with pytest.raises(ValueError):
        plan_receipt("ouro-crg","mixed",2,3,batches[::-1],[f])
    with pytest.raises(ValueError):
        plan_receipt("ouro-crg","mixed",2,3,batches,[])
    with pytest.raises(ValueError):
        plan_receipt("ouro-crg","mixed",2,4,batches,[f])


def test_final_task_requires_all_shared_fields():
    from experiments.motivation_handoff.report import check_last
    final = dict(model="xyz", responses="ids", score=23.4, rows=256, metric="accuracy")
    immediate = dict(final, k=8, step=64)
    check_last(immediate, final)
    for broken in (dict(immediate, score=999), dict(immediate, rows=42), dict(immediate, model="other"),
                   {k:v for k,v in immediate.items() if k != "score"}):
        with pytest.raises(ValueError):
            check_last(broken, final)


def test_frozen_recheck_binds_native_answer_counts_and_rejects_failed_audit(tmp_path, monkeypatch):
    from experiments.motivation_handoff import verified
    path = tmp_path / "recheck/ouro-crg/inflora/1000"
    path.mkdir(parents=True)
    result = dict(spec=dict(tag="ouro-crg", arm="inflora", budget=1000),
                  tasks=[dict(task="caesar_cipher",changed_tokens=42)])
    (path / "summary.json").write_text(json.dumps(result))
    def unsuccessful(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "audit")
    monkeypatch.setattr(verified, "native_check", unsuccessful)
    with pytest.raises(subprocess.CalledProcessError):
        verified.verify(tmp_path, "ouro-crg", "inflora", 1000)
    with pytest.raises((FileNotFoundError,ValueError)):
        verified.assert_checked(path, result)
    monkeypatch.setattr(verified, "native_check", lambda *x: None)
    verified.verify(tmp_path, "ouro-crg", "inflora", 1000)
    verified.assert_checked(path, result)
    result["tasks"][0]["changed_tokens"] = 999
    with pytest.raises(ValueError):
        verified.assert_checked(path, result)
    (path / "summary.json").write_text(json.dumps(result))
    with pytest.raises(ValueError):
        verified.assert_checked(path, result)

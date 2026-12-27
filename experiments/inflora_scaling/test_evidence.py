"""Cross-axis bookkeeping and generation replay guards (CPU only)."""
import pytest

from .evaluate import match
from .protocol import GRID, HERE, TAGS, read_csv, settings
from .series import jobs


def test_grid_no_double_counting():
    inflora,mixed = set(),set()
    for tag in TAGS:
        for n in GRID:
            inflora.update((tag,*v) for v in jobs(tag,n,None))
        for k in range(1,len(settings(tag)[2])):
            mixed.update((tag,*v) for v in jobs(tag,None,k))
        with pytest.raises(ValueError):
            jobs(tag,None,len(settings(tag)[2]))
    assert len(inflora)==100 and len(mixed)==64 and mixed < inflora
    assert all(k==len(settings(tag)[2]) for tag,n,k in inflora-mixed)


def test_all_native_controls():
    total = 0
    for tag in TAGS:
        rows = read_csv(HERE/"controls"/(tag+".csv"))
        assert [(int(r["budget"]),r["task"]) for r in rows]==[(n,t) for n in GRID for t in settings(tag)[2]]
        assert len({r["model"] for r in rows})==len(GRID)
        assert all(r["metric"]=="pass@1" for r in rows) if tag.endswith("crg") else True
        total += sum(int(r["rows"]) for r in rows)
    assert total==76374


def test_reject_mixed_and_serial_swap():
    src = dict(tag="ouro-trace",budget=128000,k=2,kind="primary",method="inflora",examples=36328)
    a = dict(source=src,score=.4,projection_sha256="weights",rows_sha256="ids",texts="texts")
    b = dict(a,source=dict(src,kind="replay"))
    match(a,b)
    for key,value in [("method","lora"),("k",1),("examples",128000),("kind","primary")]:
        with pytest.raises(ValueError):
            match(a,dict(b,source=dict(b["source"],**{key:value})))
    for key in ("score","projection_sha256","rows_sha256","texts"):
        with pytest.raises(ValueError):
            match(a,dict(b,**{key:"corrupt"}))


def test_decoder_pins():
    from .evaluate import code_id
    from .report import decoder
    from experiments.ouro_crg_full_sft.common import digest
    assert digest(code_id())==decoder()


def test_complete_suite_requires_every_archive(monkeypatch,tmp_path):
    from . import verify_suite, records
    monkeypatch.setattr(verify_suite,"HERE",tmp_path)
    monkeypatch.setattr(records,"HERE",tmp_path)
    with pytest.raises(ValueError,match="run archive"):
        verify_suite.verify("ouro-crg")


def test_offline_comparison_checks_unpaired_and_stale_rows(monkeypatch,tmp_path):
    from . import report, verify_suite
    from .protocol import csv_file
    tag = "ouro-crg"
    t = len(settings(tag)[2])
    monkeypatch.setattr(report,"REPORT",tmp_path)
    arms = report.controls(tag)
    plan = report.planned(tag)
    monkeypatch.setattr(report,"gather",lambda _: (plan,arms))
    with pytest.raises(ValueError,match="Missing pair"):
        verify_suite.tables(tag)
    for n,k in plan:
        for arm in ("lora","inflora","plain"):
            arms[n,k,arm] = arms[n,t,"lora"]
    with pytest.raises(ValueError,match="Missing serial score"):
        verify_suite.tables(tag)
    for n in GRID:
        for k in range(1,t+1):
            for arm in ("inflora","plain"):
                arms[n,k,arm+"_immediate"] = [arms[n,t,"lora"][k-1]]
    key = (4000,1,"plain_immediate")
    missing = arms.pop(key)
    with pytest.raises(ValueError,match="Missing source"):
        verify_suite.tables(tag)
    arms[key] = missing
    # The synthetic control rows have no serial archives.
    example = dict(immediate=60,final=60,both=60,lost=0,gained=0,neither=196,lost_invalid=0)
    monkeypatch.setattr(report,"paired_hits",lambda arms,n,arm:[example]*t)
    counts = report.generate(tag,True)
    csv_file(tmp_path/"tables/progress.csv",[counts])
    report.comparison([counts])
    assert verify_suite.tables(tag)==counts
    for name in ("tables/means.csv","tables/progress.csv",f"tables/{tag}/tasks.csv",
                 f"task-count/{tag}/128k.md","task-count/README.md",f"tables/{tag}/immediate.csv",
                 f"tables/{tag}/changes.csv",f"exposure/{tag}/immediate.md",f"exposure/{tag}/README.md"):
        path = tmp_path/name
        previous = path.read_bytes()
        path.write_bytes(b"stale\n")
        with pytest.raises(ValueError,match="Stale"):
            verify_suite.tables(tag)
        assert path.read_bytes()==b"stale\n"
        path.write_bytes(previous)

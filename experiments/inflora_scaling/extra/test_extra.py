"""CPU guards for historical extraction and the supplementary three-stop controls."""
from collections import Counter

import pytest
import torch

from experiments.ouro_crg_full_sft.common import digest, sha
from .. import ledger, train
from ..engine import fingerprints
from ..prefix import indices
from ..protocol import DOC, HERE, LONG, TAGS, plan, read_csv, settings
from ..report import check_trajectories, decoder
from ..trace_formats import sources
from . import schedule
from .recover import extract
from .runtime import jobs, short_inputs
from .schedule import EXTRA, EXTRA_DIR, PANEL, binding


def test_extract_uses_per_projection_history_and_fresh_storage():
    def state(*labels):
        return dict(subspace=None,updates=[(torch.full((i,4),float(i)),torch.ones(5,i)) for i in labels])
    original = {"q":state(2,3,1),"v":state(1),"empty":state(1)}
    target = {"q":state(2,3),"v":state(1),"empty":state()}
    reference = fingerprints(target,False)
    result = extract(original,reference)
    assert fingerprints(result,False)==reference
    original["q"]["updates"][0][0].zero_()
    assert fingerprints(result,False)==reference
    with pytest.raises(ValueError,match="Extracted factors"):
        extract(original,reference)
    with pytest.raises(ValueError,match="projection set"):
        extract({"v":original["v"]},reference)
    with pytest.raises(ValueError,match="inference"):
        extract(dict(target,empty=dict(subspace=1,updates=[])),reference)


def test_supplement_uses_only_the_proper_prefixes():
    rows = read_csv(DOC/"prefixes-extra.csv")
    archived = read_csv(EXTRA_DIR/"recovered.csv")
    ids = {(r["tag"],int(r["budget"]),int(r["k"])) for r in rows if not int(r["reused"])}
    assert len(rows)==108 and len(ids)==len(archived)==96
    assert ids=={(r["tag"],int(r["budget"]),int(r["k"])) for r in archived}
    assert sum(int(r["projections"]) for r in archived)==3456
    assert PANEL==(4000,16000,64000,128000,256000)
    assert ids=={(tag,*pair) for tag in TAGS for n in EXTRA for pair in jobs(tag,n,None)}
    assert ids=={(tag,*pair) for tag in TAGS for k in range(1,len(settings(tag)[2]))
                 for pair in jobs(tag,None,k)}
    for args in ((None,0),(None,10),(None,None),(4000,1),(128000,None),(8000,None)):
        with pytest.raises(ValueError):
            jobs("ouro-crg",*args)
    trials = read_csv(DOC/"trials-extra.csv")
    assert len(trials)==32
    assert [sum(int(row[key]) for row in trials) for key in
            ("examples","updates","target_tokens","train_microbatches","checkpoints")]==[
                1051912,66098,32378546,199921,96]


@pytest.mark.parametrize("tag,k",[("ouro-crg",2),("inkling-crg",1),("ouro-trace",6),("inkling-trace",7)])
def test_three_stops_are_nested_and_scoped(tag,k,tmp_path,monkeypatch):
    monkeypatch.setenv("INF_ROOT",str(tmp_path))
    original = (train.stream,train.point,train.mixed_home,ledger.point)
    with short_inputs():
        path,q,labels = train.job(tag,None,k)
        assert path==tmp_path/"extra-lora"/tag/f"{k:02}"
        assert list(labels.values())==[(n,k) for n in EXTRA]
        for g,(n,stage) in labels.items():
            serial = plan(tag,n)
            assert serial.ends[g]==stage
            source = serial.batches[:g]
            control = q.batches[:g]
            ref = schedule.point(tag,n,k)
            assert int(ref["updates"])==g
            assert int(ref["actual_examples"])==sum(map(len,source))
            assert indices(source,k)==indices(control,k)
            assert Counter(map(len,source))==Counter(map(len,control))
            assert min(len({t for t,_ in batch}) for batch in control)>=min(k,2)
            assert digest(indices(control,k))==ref["per_task_sha256"]
    assert (train.stream,train.point,train.mixed_home,ledger.point)==original
    assert train.mixed_home(tag,k)!=path
    with pytest.raises(ValueError),short_inputs():
        train.job(tag,None,len(settings(tag)[2]))
    assert (train.stream,train.point,train.mixed_home,ledger.point)==original


def test_changed_or_shared_control_manifest_is_rejected():
    tag = "inkling-trace"
    run = next(r for r in read_csv(DOC/"trials-extra.csv") if r["tag"]==tag and r["prefix"]=="2")
    spec = dict(method="lora",training="supplemental",k=2,schedule=run["schedule_sha256"],
                trainer=sha(HERE/"train.py"),decoder=decoder(),calibration=[],
                extension=binding(),microbatches=int(run["train_microbatches"]))
    rows = [dict(spec,budget=n) for n in EXTRA]
    check_trajectories(tag,rows)
    for bad in (dict(training="changed"),dict(extension="changed"),dict(microbatches=1)):
        with pytest.raises(ValueError):
            check_trajectories(tag,rows[:2]+[dict(rows[-1],**bad)])
    old = next(r for r in read_csv(DOC/"trials.csv") if r["tag"]==tag and r["prefix"]=="2")
    other = dict(rows[0],schedule=old["schedule_sha256"],budget=LONG[0])
    other.pop("extension")
    with pytest.raises(ValueError,match="Shared training"):
        check_trajectories(tag,rows+[other])
    check_trajectories(tag,rows+[dict(other,training="original")])


@pytest.mark.parametrize("tag",["ouro-trace","inkling-trace"])
def test_extra_archives_do_not_replace_original_endpoints(tag):
    for n in EXTRA:
        a,b = sources(tag,n,2,72)
        assert a[0]==EXTRA_DIR/"records"/tag/"lora-02.zip"
        assert b[0]==EXTRA_DIR/"records"/tag/f"recovered-{n}.zip"
        assert a[1]==f"extra-lora/{tag}/02/eval/000072"
        assert b[1]==f"recovered/{tag}/{n}/eval/000072"
        full,serial = sources(tag,n,8,2000)
        assert full[1]==f"eval/{tag}/mixed/{n}"
        assert serial[0]==HERE/"records"/tag/f"inflora-{n}.zip"
        assert EXTRA_DIR not in full[0].parents

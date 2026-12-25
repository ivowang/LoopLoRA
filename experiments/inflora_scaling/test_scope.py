"""Protect the two analysis axes, sampling identities and single-adapter lifecycle."""
import pytest

from experiments.ouro_crg_full_sft.common import digest
from . import scope
from .extra.schedule import PANEL
from .protocol import DOC, GRID, TAGS, read_csv, settings
from .series import active_jobs


def test_budget_vs_task_count():
    table = read_csv(DOC/"active-stages.csv")
    assert sum(scope.count(t) for t in TAGS)==81
    assert sum(int(r["task_count_pair"]) for r in table)==50
    assert sum(int(r["full_evaluation"]) for r in table)==81
    assert sum(int(r["immediate"]) for r in table)==324
    assert sum(int(r["exposure_endpoint"]) for r in table)==36
    for r in table:
        tag,n,k = r["tag"],int(r["budget"]),int(r["k"])
        total = len(settings(tag)[2])
        assert int(r["task_count_pair"])==(n in PANEL and tag==scope.TRACK)
        assert int(r["full_evaluation"])==scope.includes(tag,n,k)
        assert int(r["development_tasks"])==(total if scope.includes(tag,n,k) else 1)
        if tag!=scope.TRACK:
            assert active_jobs(tag,n,None)==[(n,total)]
            with pytest.raises(ValueError):
                active_jobs(tag,None,k)


def test_plain_matches_order_and_uses_only_one_adapter():
    from .plain import runtime as p
    from . import ledger,train
    ordinary = train.job
    tool = ledger.job
    examples = steps = singles = complete = 0
    for n in GRID:
        with p.serial(n):
            path,plan,cuts = train.job(scope.TRACK,None,p.T)
            assert path==p.home(n) and list(cuts.values())==[(n,i) for i in range(1,p.T+1)]
            assert ledger.job is train.job and ledger.manifest is train.manifest
            assert ledger.point is train.point
            with pytest.raises(ValueError):
                train.job(scope.TRACK,n,None)
            with pytest.raises(ValueError):
                train.job("inkling-crg",None,p.T)
            for g,(_,k) in cuts.items():
                ids = p.positions(n,k)
                if n in PANEL or k==p.T:
                    complete += 1
                    assert ids==list(range(p.T))
                else:
                    singles += 1
                    assert ids==[k-1]
                if n in PANEL and k==1:
                    ref = next(r for name in ("prefixes.csv","prefixes-extra.csv")
                               for r in read_csv(DOC/name) if (r["tag"],int(r["budget"]),int(r["k"]))
                               ==(scope.TRACK,n,k))
                    assert digest(plan.batches[:g])==ref["mixed_sha256"]==ref["inflora_sha256"]
            examples += sum(map(len,plan.batches))
            steps += len(plan.batches)
        assert train.job is ordinary and ledger.job is tool
    assert (examples,steps,singles,complete)==(511000,31930,36,54)


def test_serial_ledger_rejects_optimizer_reset(monkeypatch):
    from .plain import runtime as p
    def fake(tag,budget,prefix,**kwargs):
        records = {}
        for k in range(1,p.T+1):
            r = p.point(tag,1000,k)
            step = int(r["updates"])
            records[1000,k] = dict(stage=1,step=step,micro=step,closed=None,optimizer_step=6,
                                   examples=int(r["examples"]),tokens=int(r["target_tokens"]))
        return p.home(1000),records,[]
    monkeypatch.setattr(p.ledger,"verify_run",fake)
    with pytest.raises(ValueError,match="Optimizer reset"):
        p.resolve(1000)


def test_first_task_checks_compare_batches_and_report_numeric_differences(tmp_path):
    from experiments.ouro_crg_full_sft.common import read,write
    from experiments.ouro_peft_order.archive import unpack
    from .plain.records import single_task
    from .extra.schedule import EXTRA,EXTRA_DIR
    from .protocol import HERE
    for n in PANEL:
        parent = EXTRA_DIR if n in EXTRA else HERE
        mix = read(parent/"evidence"/scope.TRACK/f"lora-{n}-01.json")
        dest = tmp_path/str(n)
        unpack(parent/"records"/scope.TRACK/"lora-01.zip",dest)
        logs = sorted(dest.glob("*/ouro-crg/01/records/*.json"))
        proof = single_task(n,mix,logs)
        assert proof["same_factors"] and proof["same_projection"] and not proof["changed_tasks"]
        other = dict(mix,merged="other",scores=[dict(r,responses="changed") for r in mix["scores"]])
        proof = single_task(n,other,logs)
        assert not proof["same_projection"] and len(proof["changed_tasks"])==10
        bad = read(logs[0])
        bad["updates"][0]["batch"] = "other"
        write(logs[0],bad)
        with pytest.raises(ValueError,match="batch drift"):
            single_task(n,mix,logs)

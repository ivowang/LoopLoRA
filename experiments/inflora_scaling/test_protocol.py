"""CPU-only regressions for budgets, curriculum prefixes and history isolation."""
from collections import Counter
import os
from random import Random

import pytest
import torch

from looplora.inflora import Subspace, input_basis, update_subspace
from looplora.inflora_layer import InfLoRALinear
from .engine import immutable, rank_stats, space_stats
from .prefix import assign, compare, indices, stream
from .protocol import DOC, GRID, LONG, TAGS, device, plan, read_csv, recipe, settings, stages
from .train import job, point


def test_allocation(monkeypatch):
    monkeypatch.setenv("CUDA_DEVICE_ORDER","PCI_BUS_ID")
    for g in ("","0","3","0,4","4,5","8"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES",g)
        with pytest.raises(ValueError):
            device()
    for gpu in "4567":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES",gpu)
        assert device()==gpu


def test_grid():
    assert GRID[-1]==256000 and len(GRID)==9
    assert sum(len(stages(t,n)) for t in TAGS for n in GRID)==100
    assert sum(len(stages(t,n)) for t in TAGS for n in LONG)==72
    assert sum(len(settings(tag)[2])-1 for tag in TAGS)==32
    with pytest.raises(ValueError):
        plan("ouro-trace",512000)
    with pytest.raises(ValueError):
        stream("inkling-trace",8)
    rows = read_csv(DOC/"prefixes.csv")
    assert len(rows)==72 and sum(int(r["reused"]) for r in rows)==8
    assert sum(int(r["actual_examples"]) for r in rows if r["budget"]=="256000" and
               r["reused"]=="0")==4207650


@pytest.mark.parametrize("tag",TAGS)
def test_inflora_recipe(tag):
    config = recipe(tag)
    assert config["learning_rate"]==.0005 and config["rank"]==8
    assert config["method"]=="inflora" and config["auxiliary_depth_weight"]==0
    q = plan(tag,1000)
    for stage,ix in enumerate(q.cal):
        groups = [b for b in q.batches if b[0][0]==stage]
        assert ix==[i for b in groups for t,i in b][:128]


def test_prefixes_are_not_the_full_task_mixed_stream():
    assert point("ouro-crg",128000,2)["actual_examples"]=="25600"
    assert point("inkling-trace",128000,2)["actual_examples"]=="36328"
    assert point("inkling-trace",128000,6)["actual_examples"]=="93617"
    assert point("inkling-trace",256000,6)["actual_examples"]=="187233"


@pytest.mark.parametrize("k",[1,2,3])
def test_exact_quota(k):
    serial = [[(t,i) for i in range(a,a+5)] for t in range(k) for a in range(0,20,5)]
    mixed = assign(serial,k,Random(5))
    compare(serial,mixed,k)
    assert mixed is not serial and (k>1 or mixed==serial)
    if k>1:
        assert all(len({t for t,_ in b})==k for b in mixed)
    with pytest.raises(ValueError):
        compare(serial,mixed[:-1],k)
    with pytest.raises(ValueError):
        compare(serial,mixed+[[ (k,0) ]],k)
    with pytest.raises(ValueError):
        compare(serial, [mixed[0][:-1], mixed[0][-1:]]+mixed[1:],k)


@pytest.mark.parametrize("tag,k",[("ouro-crg",1),("inkling-trace",6)])
def test_two_stops(tag,k,monkeypatch,tmp_path):
    monkeypatch.setenv("INF_ROOT",str(tmp_path))
    _,p,labels = job(tag,None,k)
    assert list(labels.values()) == [(n,k) for n in LONG]
    for g,(n,_) in labels.items():
        q = plan(tag,n)
        assert list(q.ends)[k-1] == g
        assert indices(p.batches[:g],k)==indices(q.batches[:g],k)
        hist = Counter(len({t for t,_ in b}) for b in p.batches[:g])
        assert set(hist)==({1} if k==1 else {5,6})


def test_protected_and_available_directions():
    generator = torch.Generator().manual_seed(101)
    memory = None
    layer = InfLoRALinear(torch.nn.Linear(32,23))
    for step in range(3):
        x = torch.randn(32,6,generator=generator,dtype=torch.float64)
        cov = x@x.T
        a = input_basis(cov,memory,8)
        layer.start_task(a)
        assert rank_stats(layer)["rank"]<=6
        layer.finish_task()
        memory = layer.subspace = update_subspace(cov,memory,.96)
        assert space_stats(cov,memory,.96)["residual_energy"]<=.04000001
    layer.subspace = Subspace(torch.eye(32)[:,:1],"remove")
    layer.start_task(torch.eye(32)[:1])
    with pytest.raises(ValueError):
        rank_stats(layer)


def test_history_prefix():
    assert immutable({"a":[1]},{"a":[1,2]})
    assert not immutable({"a":[1]},{"a":[2]})
    assert not immutable({"a":[1]},{"b":[1]})

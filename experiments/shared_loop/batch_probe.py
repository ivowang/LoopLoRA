"""Replay a mixed/singleton disagreement with identical tokens and independently verified Q/V writes."""
from functools import partial
from unittest.mock import patch

import torch

from looplora import run
from looplora.shared_loop.vllm import attach, engine_for
from . import probe
from .evaluate import restore
from .gap_probe import cache_start, conditions
from .layer_probe import Witness
from .protocol import RANK, ROOT, digest, order, read, sources, treatment


def divergence(mixed, single):
    a, b = mixed["response"][0], single["response"][0]
    if mixed["response"] == single["response"]:
        return None
    index = next((i for i,(x,y) in enumerate(zip(a,b)) if x != y), None)
    if index is None:
        raise ValueError("Inconsistent native stopping with a shared token prefix.")
    data = dict(position=index, prefix=a[:index], tokens=[a[index],b[index]])
    for label,source,here,other in (("mixed",mixed,a,b),("single",single,b,a)):
        scores = dict(source["scores"][index])
        if here[index] not in scores or not scores[here[index]] == max(scores.values()):
            raise ValueError("Different first choice.")
        data[f"{label}_gap"] = (max(scores.values()) - scores[other[index]] if other[index] in scores else None)
        data[f"{label}_scores"] = source["scores"][index]
    return data


def requests(engine, worker, model, cfg, ids, limit):
    with Witness(worker.layers,cfg.train_depth,0) as w:
        w.watch_served(worker.pairs,model,cfg.model)
        with model.register_forward_pre_hook(partial(cache_start,w),with_kwargs=True):
            with patch.object(engine,"sampling_params",partial(engine.sampling_params,logprobs=10)):
                outputs = engine._completions(ids,limit)
        counts = worker.check()
        w.size = counts["forwards"]
        _, observed = w.result()
        if observed != counts["tokens"]*counts["projections"]*cfg.train_depth:
            raise ValueError("Missing actual token rows.")
    rows = []
    for response in outputs:
        scores = [[(int(k),float(v.logprob)) for k,v in sorted(item.items(),key=lambda x:(-x[1].logprob,x[0]))[:10]]
                  for item in response.logprobs]
        rows.append(dict(response=[list(response.token_ids),response.finish_reason],scores=scores))
    if len(rows) != len(ids) or (len(ids)>1 and rows[0]["response"] != rows[-1]["response"]):
        raise ValueError("Unstable duplicate request.")
    return rows[0] | dict(counts=counts,checks=observed,responses=[r["response"] for r in rows])


def binding(path):
    return dict(decode=digest(read(path/"decode.json")),probe=digest(read(path/"probe.json")),
                code=sources("experiments/shared_loop/batch_probe.py","experiments/shared_loop/gap_probe.py",
                             "experiments/shared_loop/layer_probe.py"))


@torch.inference_mode()
def collect(model,bench,arm):
    cfg,path,state,meta,identity = probe.inputs(model,bench,arm,True)
    decoded = read(path/"decode.json")
    if decoded["binding"] != identity or decoded["reload"]["single_match"]:
        raise ValueError("Expected a flagged preflight.")
    t = treatment(arm)
    if t.kind != "lag":
        raise ValueError("Expected a Lag intervention.")
    engine = engine_for(cfg,len(order(cfg,bench)))
    runner,worker = attach(engine,cfg,t.kind,RANK)
    ids = probe.prompts(cfg,bench,engine.tokenizer)
    if digest(ids) != decoded["prompts"]:
        raise ValueError("Different preflight prompts.")
    examples = [ids[0],ids[7],ids[-1],ids[0]]
    core = runner.get_model()
    modes = {}
    for name,variant in [*conditions(state),("replay",state)]:
        restore(engine,runner,worker,cfg,variant,meta,t.host)
        mixed = requests(engine,worker,core,cfg,examples,probe.LENGTH)
        single = requests(engine,worker,core,cfg,examples[:1],probe.LENGTH)
        if name in ("actual","replay") and (mixed["responses"] != decoded["reload"]["original"]
                                            or single["responses"] != decoded["reload"]["single"]):
            raise ValueError("Different batch composition replay.")
        diff = divergence(mixed,single)
        common = examples[0] + modes.get("actual",{"divergence":diff})["divergence"]["prefix"]
        forced = [common,examples[1],examples[2],common]
        a = requests(engine,worker,core,cfg,forced,1)
        b = requests(engine,worker,core,cfg,forced[:1],1)
        modes[name] = dict(mixed=mixed,single=single,divergence=diff,forced_mixed=a,forced_single=b)
    if modes["actual"] != modes["replay"]:
        raise ValueError("Unstable repeated batch probe.")
    run.write_json(path/"batch-check.json",dict(binding=binding(path),modes=modes))


def verify(model,bench,arm):
    path = ROOT / "preflight" / model / bench / arm
    report = read(path/"batch-check.json")
    modes = report["modes"]
    reload = read(path/"decode.json")["reload"]
    if (report["binding"] != binding(path) or set(modes) != {"actual","current_only","host_only","replay"}
            or modes["actual"] != modes["replay"] or modes["actual"]["mixed"]["responses"] != reload["original"]
            or modes["actual"]["single"]["responses"] != reload["single"]):
        raise ValueError("Incorrect mixed/singleton bindings or decisions.")
    for row in modes.values():
        if (digest(divergence(row["mixed"],row["single"])) != digest(row["divergence"])
                or any(row[key]["checks"] <= 0 for key in ("mixed","single","forced_mixed","forced_single"))):
            raise ValueError("Inconsistent divergence or cache coverage.")
    return digest(report)

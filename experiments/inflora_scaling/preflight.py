"""Disposable two-task/restart checks, on actual native models. No score or adapter retained."""
from argparse import ArgumentParser
from io import BytesIO
import time

import torch
from experiments.ouro_crg_full_sft.common import lock, log, read, sha, write
from .engine import Learner, fingerprints, identity, immutable, train_data, training_model
from .merge import materialize
from .prefix import stream
from .protocol import HERE, TAGS, check, device, plan, root


def pilot_path(tag, mixed):
    return root()/"preflight"/tag/("lora.json" if mixed else "inflora.json")


def binding(tag):
    return dict(identity(tag), materialize=sha(HERE/"merge.py"))


def verify(tag, mixed):
    path = pilot_path(tag,mixed)
    r = read(path)
    check(r["tag"]==tag and r["mixed"]==mixed and r["code"]==binding(tag) and
          r["restart_identical"] and r["merge_identical"] and r["stage"]==(1 if mixed else 2),
          "Missing or stale native pilot")
    return sha(path)


def copy_state(obj):
    buf = BytesIO()
    torch.save(obj,buf)
    buf.seek(0)
    return torch.load(buf,weights_only=True,map_location="cpu")


def same(a,b):
    if isinstance(a,torch.Tensor):
        return a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(same(u,v) for u,v in zip(a,b,strict=True))
    return a==b


def run(tag, mixed):
    start = time.monotonic()
    code = binding(tag)
    p = stream(tag,3) if mixed else plan(tag,1000)
    log("load_pilot",tag=tag,mixed=mixed,gpu=device())
    with training_model(tag) as backend:
        data = train_data(tag,backend)
        e = Learner(tag,backend,mixed)
        torch.cuda.reset_peak_memory_stats()
        def group(i):
            return [data[t][j] for t,j in p.batches[i]]
        def calibration(t):
            return [data[t][j] for j in p.cal[t][:5]]
        actions, steps = [],[]
        def take(rows):
            stats = e.step(rows)
            log("pilot_step",stage=e.stage,**stats)
            steps.append(stats)
            return stats
        actions.append(e.begin(None if mixed else calibration(0)))
        take(group(0))
        if not mixed:
            actions.append(e.finish(calibration(0)))
            prior = fingerprints(e.weights(),False)
            boundary = copy_state(e.snapshot())
            e.restore(boundary)
            check(same(boundary,copy_state(e.snapshot())), "Task boundary restart")
            del boundary
            actions.append(e.begin(calibration(1)))
            take(group(next(iter(p.ends))))
        position = 1 if mixed else next(iter(p.ends))+1
        saved = copy_state(e.snapshot())
        reference = take(group(position))
        expected = copy_state(e.snapshot())
        grads = [a.grad.cpu().clone() for a in e.params]
        e.restore(saved)
        observed = take(group(position))
        check(reference==observed and same(expected,copy_state(e.snapshot())) and
              all(torch.equal(x.grad.cpu(),y) for x,y in zip(e.params,grads,strict=True)), "Mid-task restart")
        del expected,saved
        # Isolated memory stress, never reused in a formal training trajectory.
        samples = [x for col in data for x in col]
        widest = max(samples,key=lambda x:len(x.ids))
        longest = max(samples,key=lambda x:len(x.target_ids))
        take([widest,longest])
        if not mixed:
            actions.append(e.finish(calibration(1)))
            check(immutable(prior,fingerprints(e.weights(),False)), "Previous task changed")
        e.check_base()
        weights = e.weights()
        if mixed:
            e.bank.finish_task()
        e.bank.set_folded(True)
        backend.model.eval()
        folded = {k:(v._merged_base if mixed else v.merged_weight).cpu().clone() for k,v in e.layers.items()}
        for t in list(backend.targets()):
            setattr(t.parent,t.attribute,getattr(t.parent,t.attribute).base)
        materialize(backend,weights,mixed)
        for t in backend.targets():
            w = getattr(t.parent,t.attribute).weight
            check(torch.equal(folded[t.name],w.cpu()), "Independent materialization mismatch")
        check(code==binding(tag),"Pilot changed during execution")
        result = dict(tag=tag,mixed=mixed,stage=e.stage,code=code,steps=steps,actions=actions,
                      restart_identical=True,merge_identical=True,context=len(widest.ids),
                      longest_answer=len(longest.target_ids),seconds=time.monotonic()-start,
                      peak=torch.cuda.max_memory_allocated(),gpu=device())
        write(pilot_path(tag,mixed),result)
        log("pilot_verified",tag=tag,mixed=mixed,seconds=result["seconds"],peak=result["peak"])


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    cli.add_argument("--method",choices=["inflora","lora"],required=True)
    args = cli.parse_args()
    mixed = args.method=="lora"
    path = pilot_path(args.tag,mixed)
    with lock(root()/"devices"/device()), lock(path.with_suffix(".lock")):
        if path.exists():
            verify(args.tag,mixed)
        else:
            run(args.tag,mixed)

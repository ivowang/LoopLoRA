"""One frozen exit VJP per eligible batch. Diagnostics on dev and a replayed step are distinct."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.long_training_retention.catalog import require, sha
from experiments.loop_correction.prefix import load_backend
from looplora.training import pack_examples
from . import generate, positions, routing, probe, risk, sketch, gradients, lowrank


@dataclass
class Pick:
    which: np.ndarray
    position: np.ndarray
    flat: torch.Tensor
    source: torch.Tensor
    targets: torch.Tensor
    rivals: torch.Tensor


@torch.no_grad()
def choose(z3, z4, labels, groups):
    valid = labels[:,1:] != -100
    batch, source = torch.where(valid)
    y = labels[:,1:][valid]
    out = positions.readout(z3,z4,y)
    q = batch.cpu().numpy()
    a = {k:out[k].cpu().numpy() for k in ("gap","third_gap","tie3")}
    eligible,_ = positions.eligible(q, a)
    pick = positions.sample_positions(q,eligible,groups)
    which = q[pick]
    offset = np.r_[0,np.cumsum(np.bincount(q))[:-1]]
    position = np.flatnonzero(pick)-offset[which]
    flat = torch.as_tensor(np.flatnonzero(pick),device=y.device)
    return Pick(which,position,flat,source[flat],y[flat],out["c"][flat])


def scored(z4, pick):
    """Use paired indices, retaining the individual positions up to the final VJP sum."""
    return z4[pick.flat,pick.targets].float()-z4[pick.flat,pick.rivals].float()


def selected_pairs(x, dy, ids, cutoff, verify=True):
    """The answer position depends on all earlier tokens, including the prompt."""
    x, dy = x.index_select(1,ids), dy.index_select(1,ids)
    if verify is not False:
        future = torch.arange(x.size(2),device=x.device)[None,:] > cutoff[:,None]
        failed = (dy.ne(0).any(dim=(0,3)) & future).any()
        if isinstance(verify,list):
            verify.append(failed)
        else:
            require(not failed, "Adjoint reached a future input")
    return x, dy


def packet(i, q, denom, raw):
    """Independent directional oracle. Axis 0 is real full path, then last call."""
    effects = np.stack([raw.sum(0),raw[-1]])
    erosion = -(effects-effects[:,:,[i-1]])/denom[None,:,None]
    components = np.stack([erosion.sum(0)*.5, (erosion[0]-erosion[1])*.5])
    return erosion, risk.centered(risk.hash_rows(i,q,32),components)


def tangent(router, batch, prefix, chooser, callback, timing=None):
    """The ordinary forward attaches output hooks. During checkpoint recomputation hooks are inert."""
    started = time.monotonic()
    backend = router.backend
    router.select(prefix,prefix)
    embed = backend.model.get_input_embeddings()(batch.ids).detach().requires_grad_(True)
    valid = batch.labels[:,1:] != -100
    with backend.calibration_context(), gradients.capture(router.layers) as tape:
        router.inputs = []
        router.capture = True
        try:
            s3,s4 = backend.hidden_from_embeds(embed,batch.attention,(3,4))
        finally:
            router.capture = False
        require(len(router.inputs) == 24, "Missing exit state")
        boundary = (router.inputs[0][0].detach(), [kwargs for _,kwargs in router.inputs])
        router.inputs = []
        z4 = backend.project(s4[:,:-1][valid])
        with torch.no_grad():
            pick = chooser(s3,z4,valid)
        if timing is not None:
            torch.cuda.synchronize()
            timing["forward_seconds"] += time.monotonic()-started
        if not len(pick.which):
            return None
        started = time.monotonic()
        margins = scored(z4,pick)
        tape.backward(margins.sum(),embed)
        if timing is not None:
            torch.cuda.synchronize()
            timing["vjp_seconds"] += time.monotonic()-started
        started = time.monotonic()
        ids = torch.as_tensor(pick.which, device=embed.device)
        with torch.no_grad():
            checks = []
            def fetch(d,a,b):
                return selected_pairs(*tape.fetch(d,a,b),ids,pick.source,verify=checks)
            out = callback(pick,margins.detach(),fetch)
            require(not torch.stack(checks).any(), "Noncausal projection adjoint")
        if timing is not None:
            torch.cuda.synchronize()
            timing["statistics_and_oracle_seconds"] += time.monotonic()-started
        return pick, margins.detach(), out, boundary


def folded_slope(x,dy,old,new):
    """Independent small-step control using the actual rounded deployment matrices."""
    dw = torch.stack(new).float()-torch.stack(old).float()
    moved = x.float().flatten(1,2) @ dw.mT
    return (moved.view_as(dy)*dy.float()).sum(dim=(0,2,3),dtype=torch.float64)


def local_test(router, batch, pick, directions, old):
    """Separate dev-only audit. Reuse the same y,c,position, even if the answer has changed."""
    def measure(_, denominator, fetch):
        raw = torch.zeros(4,len(pick.which),directions.m,device=denominator.device,dtype=torch.float64)
        rounded = torch.zeros(4,len(pick.which),device=denominator.device,dtype=torch.float64)
        for d in range(4):
            for a in range(0,directions.p,8):
                b = min(directions.p,a+8)
                x,dy = fetch(d,a,b)
                raw[d] += directions.response(x.float(),dy.float(),slice(a,b))
                rounded[d] += folded_slope(x,dy,router.bank[11][a:b],router.bank[12][a:b])
        return raw,rounded

    _,pre,(raw,rounded),current = tangent(router,batch,11,lambda *_:pick,measure)
    with torch.no_grad():
        def fixed(state):
            valid = batch.labels[:,1:] != -100
            return scored(router.backend.project(state[:,:-1][valid]),pick)
        _,post,_ = router.chain(batch,12,12)
        factual = fixed(post)-pre
        fresh = fixed(router.finish(current,12))-pre
        stale = fixed(router.finish(old,12))-fixed(router.finish(old,11))
        dy = raw[:,:,11]-raw[:,:,10]
        return torch.stack((factual,stale,fresh,dy.sum(0),dy[-1],
                            rounded.sum(0),rounded[-1])).cpu().numpy()


def independent(keys, d):
    """One held-out low-rank displacement independent of the hashes, model and proposed directions."""
    gen = torch.Generator(device="cpu").manual_seed(391129)
    def draw():
        return torch.randn(8,d,generator=gen)/d**.5
    return {key:dict(updates=[(draw(),draw().T.contiguous())]) for key in keys}


def audit_directions(keys,d):
    """Evaluate a pure random displacement by differencing the last two affine scores."""
    return independent(keys,d), {name:dict(updates=[]) for name in keys}


def driver():
    return {Path(module.__file__).name: sha(module.__file__)
            for module in (gradients,lowrank,risk,sketch)} | {"calibrate.py":sha(__file__)} | probe.driver()


def check_projections(expected, current):
    require(expected == {str(j):current[j] for j in range(1,11)},
            "Stage projections changed since the factual and hybrid measurements")


def confirm_selection(data, metrics, i):
    mask = data["pick"]
    require(np.array_equal(data["q"][mask], metrics["q"]) and
            np.array_equal(data["pos"][mask], metrics["pos"]) and
            np.array_equal(data["c"][mask], metrics["c"]) and
            np.array_equal(data["target"][mask], metrics["y"]) and
            np.array_equal(data["oo"][mask], metrics["denom"]),
            f"Exit VJP did not use exactly the selected positions/competitors at {i}")


def collect(router, stream, directions, examples, refs, i, split, device):
    tok = router.backend.tokenizer
    groups = [positions.prompt_group(r["prompt"]) for r in refs]
    samples = []
    timing = dict(batches=0, backward=0, selected=0, extra_dev_vjp=0, audit_seconds=0.,
                  inputs=0, forward_seconds=0., vjp_seconds=0., statistics_and_oracle_seconds=0.,
                  compression_seconds=0., evaluation_seconds=0.)
    for group in positions.batches(examples):
        batch = pack_examples([examples[q] for q in group],tok.pad_token_id,device)
        timing["batches"] += 1
        timing["inputs"] += int(batch.attention.sum())
        def selector(s3,z4,valid):
            z3 = router.backend.project(s3[:,:-1][valid])
            return choose(z3,z4,batch.labels,[groups[q] for q in group])

        def add(pick,denom,fetch):
            return stream.add(np.array(group)[pick.which],denom,directions,fetch)

        torch.cuda.synchronize()
        got = tangent(router,batch,i,selector,add,timing)
        if got is None:
            continue
        pick, m, raw, boundary = got
        timing["backward"] += 1
        timing["selected"] += len(pick.which)
        result = dict(q=np.array(group)[pick.which], pos=pick.position,
                      y=pick.targets.cpu().numpy(), c=pick.rivals.cpu().numpy(),
                      denom=m.cpu().numpy().astype(float), raw=raw.cpu().numpy())
        if split == "dev":
            tick = time.monotonic()
            result["local"] = local_test(router, batch, pick, directions, boundary)
            timing["extra_dev_vjp"] += 1
            timing["audit_seconds"] += time.monotonic()-tick
        samples.append(result)
        del raw, boundary, got, m
    if not samples:
        return None, timing
    order = np.argsort(np.concatenate([s["q"] for s in samples]))
    out = {}
    for key in samples[0]:
        axis = int(key in ("raw","local"))
        out[key] = np.concatenate([s[key] for s in samples],axis=axis).take(order,axis=axis)
    return out,timing


def calibrate_pool(router, directions, arm, split, pool, folder, device):
    from experiments.ouro_crg_full_sft.model import encoded
    state = sketch_rows = None
    history = 0
    results = []
    tok = router.backend.tokenizer
    for i in range(1,10):
        link = generate.root() / "probe" / arm / f"{split}-{i}.npz"
        rec = json.loads(link.with_suffix(".json").read_bytes())
        check_projections(rec["identity"]["weights"],router.hashes)
        require(rec["sha"] == sha(link) and rec["identity"]["driver"] == probe.driver()
                and rec["identity"]["arm"] == arm and rec["identity"]["split"] == split
                and rec["identity"]["i"] == i, "Wrong intervention source")
        examples = encoded(tok,pool[i-1])
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        baseline = torch.cuda.memory_allocated()
        stream = sketch.Streaming(i,48,2048,device)
        with_probes = torch.cuda.memory_allocated()
        metrics, time_info = collect(router,stream,directions,examples,pool[i-1],i,split,device)
        extraction_peak = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        arrays = dict()
        if metrics is None:
            require(rec["picked"] == 0, "No eligible samples found despite nonempty probe")
        else:
            with np.load(link,allow_pickle=False) as source:
                confirm_selection(source,metrics,i)
            history += 1
            erosion, rows = packet(i,metrics["q"],metrics["denom"],metrics["raw"])
            arrays.update({k:v for k,v in metrics.items() if k not in ("y","c")})
            arrays.update(erosion=erosion, hashed=rows)
            sketch_rows = risk.merge(sketch_rows,rows,i,history)
            tick = time.monotonic()
            single,state = stream.finalize(state,directions,i-1,history)
            torch.cuda.synchronize()
            time_info["compression_seconds"] = time.monotonic()-tick
            tick = time.monotonic()
            arrays["lowrank"] = sketch.evaluate(single,directions)
            del single
            time_info["evaluation_seconds"] += time.monotonic()-tick
        del stream
        if state is not None:
            tick = time.monotonic()
            arrays.update(merged_hashed=sketch_rows,merged_lowrank=sketch.evaluate(state,directions))
            time_info["evaluation_seconds"] += time.monotonic()-tick
        require(all(np.isfinite(x).all() for x in arrays.values()),"Invalid derivative, moment or compression")
        target = folder / f"{split}-{i}.npz"
        probe.save_npz(target,arrays)
        fit_peak = torch.cuda.max_memory_allocated()
        item = dict(i=i,split=split,probe=rec["sha"],elapsed=time.monotonic()-start,
                    baseline=baseline,with_probes=with_probes,extraction_peak=extraction_peak,
                    fit_peak=fit_peak,peak=max(extraction_peak,fit_peak),sha=sha(target),rows=len(examples),
                    history=history,**time_info)
        results.append(item)
        print(json.dumps(item),flush=True)
    return results


def run(arm):
    from experiments.ouro_crg_full_sft.common import lock,write
    from . import local
    start = time.monotonic()
    dest = generate.root()/"calibration"/arm
    pools, db = generate.panel_source(arm)
    near = local.load(arm)
    device = torch.device("cuda",0)
    with lock(dest/"worker.lock"), load_backend(generate.TAG) as backend:
        weights = routing.states(arm,db)
        router = routing.Routing(backend,weights,db)
        for j,state in enumerate(near,11):
            router.add(j,state)
        refs = [*weights.values(),*near,*audit_directions(router.keys,2048)]
        directions = sketch.Directions(router.keys,refs,2048,device)
        backend.model.eval()
        with router.installed():
            measurements = []
            for split in ("train","dev"):
                measurements += calibrate_pool(router,directions,arm,split,pools[split],dest,device)
        write(dest/"complete.json",dict(arm=arm,program=driver(),torch=str(torch.__version__),
            elapsed=time.monotonic()-start, gpu=str(torch.cuda.get_device_properties(0).uuid),
            projections=router.hashes,step=sha(local.target(arm)/"complete.json"),panels=measurements))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=generate.ARMS)
    run(**vars(parser.parse_args()))

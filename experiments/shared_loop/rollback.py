"""Frozen-stage generation interventions on the historical development tuning split only."""
from dataclasses import replace
from itertools import product
import os
from pathlib import Path
from time import monotonic

import torch

from experiments.working_memory.integrity import tensor_hash, worker_weights
from experiments.working_memory.train import checkpoint
from looplora import run
from looplora.shared_loop.vllm import attach, engine_for
from . import protocol as p, sd_intervention as sd
from .controls import merged

ROOT = p.ROOT/"rollback"
ARMS = ("lag-sd-lora","protect-sd-lora","lag-inflora","lag-lora","lag")
SD = ("lag-sd-lora","protect-sd-lora")
FINAL = ("no_host","no_shared","no_previous")


def stages(arm,n):
    if arm not in ARMS or n < 2:
        raise ValueError("Expected a complete registered trajectory.")
    return [n] if arm == "lag" else list(range(2,n+1))


def labels(arm,i,n):
    if i not in stages(arm,n):
        raise ValueError("Unexpected stage.")
    if arm == "lag":
        return ("full","no_previous","replay")
    bits = 3 if arm == "lag-sd-lora" else 2
    cells = tuple("".join(v) for v in product("01",repeat=bits))
    extras = FINAL if i == n and arm != "protect-sd-lora" else ()
    return (*cells,*extras,"replay")


def end_cell(arm):
    return {"lag":"full","lag-sd-lora":"111"}.get(arm,"11")


def remove(bank,arm):
    clean = {}
    for k,state in bank.items():
        if arm == "lag-inflora":
            clean[k] = state | {"updates":[(a,torch.zeros_like(b)) for a,b in state["updates"]]}
        else:
            field = "c" if arm == "lag-sd-lora" else "b"
            branches = [v | {field:torch.zeros_like(v[field])} for v in state["all"]["branches"]]
            clean[k] = state | {"all":state["all"] | {"branches":branches}}
    return clean


def silence(shared,keys):
    layers = {name:w | {k:torch.zeros_like(w[k]) for k in keys} for name,w in shared["layers"].items()}
    return shared | {"layers":layers}


def variants(arm,i,n,before,after):
    """Build independent views of immutable states. Every view specifies a host weight witness."""
    expected = labels(arm,i,n)
    h,s = after["bank"],after["shared"]
    if s["count"] != i or bool(s["layers"]) != (arm != "protect-sd-lora"):
        raise ValueError("Wrong post-switch checkpoint.")
    if arm == "lag":
        if h is not None or before is not None:
            raise ValueError("Independent Lag has no host or entry comparison.")
        return {"full":(None,s,"base"), "no_previous":(None,silence(s,("b1",)),"base"),
                "replay":(None,s,"base")}
    left,entry = before["bank"],before["shared"]
    if not h or set(h) != set(left) or entry["count"] != i-1 or set(entry["layers"]) != set(s["layers"]):
        raise ValueError("Incompatible consecutive checkpoints.")
    out = {}
    if arm in SD:
        banks = sd.interventions(left,h,i)
        for key in ("00","01","10","11"):
            bank = banks[("current" if key[0]=="1" else "restored") + ("_on" if key[1]=="1" else "_off")]
            source = {"00":"entry","11":"end"}.get(key,"hybrid")
            if arm == "protect-sd-lora":
                out[key] = (bank,s,source)
            else:
                out[key+"0"],out[key+"1"] = (bank,entry,source),(bank,s,source)
    else:
        out.update({"00":(left,entry,"entry"),"01":(left,s,"entry"),
                    "10":(h,entry,"end"),"11":(h,s,"end")})
    if i == n and "no_host" in expected:
        out["no_host"] = (remove(h,arm),s,"base")
        out["no_shared"] = (h,silence(s,("b0","b1")),"end")
        out["no_previous"] = (h,silence(s,("b1",)),"end")
    out["replay"] = (left,entry,"entry")
    if tuple(out) != expected:
        raise ValueError("Incomplete interventions.")
    return out


def replay_check(outputs,first,previous,tasks):
    if set(outputs[first]) != set(tasks) or outputs[first] != outputs["replay"]:
        raise ValueError("Restored and reloaded outputs differ.")
    if previous is not None and (set(previous) != set(tasks[:-1])
                                or any(outputs[first][k] != v for k,v in previous.items())):
        raise ValueError("Consecutive switch outputs disagree.")


def inputs(model,bench,arm):
    """Match the SD diagnostic panel, while using the appropriate engine for this host."""
    original,_,rows,meta = sd._inputs(model,bench)
    cfg = p.recipe(model,bench,arm)
    dest = ROOT/model/bench/arm
    path = Path(cfg.run_dir)
    training = p.read(path/"training.json")
    seal = p.signature(cfg,bench,arm)
    name = f"release-{p.digest(sorted(ARMS))[:16]}.json"
    lock = p.read(p.ROOT/name)
    if (lock != p.read(p.HERE/"report"/name) or training["signature"] != seal
            or lock["plans"][f"{model}-{bench}-{arm}"]["signature"] != seal
            or list(rows) != p.order(cfg,bench) or len(training["stages"]) != len(rows)
            or sum(map(len,rows.values())) != {"trace":469,"crg":640}[bench]):
        raise ValueError("Inconsistent rollback release, training signature or dev tasks.")
    for field in ("eval_batch","max_length","max_new_tokens","train_depth","dtype","vllm_max_num_seqs",
                  "vllm_max_num_batched_tokens","eval_seed","manifest"):
        if getattr(original,field) != getattr(cfg,field):
            raise ValueError(f"Different historical grouping or model setting at {field}.")
    binding = dict(model=model,bench=bench,arm=arm,order=list(rows),release=p.digest(lock),training=seal,
                   files=p.sources("experiments/shared_loop/rollback.py","experiments/shared_loop/rollback_runner.py",
                                   "experiments/shared_loop/controls.py","experiments/shared_loop/sd_intervention.py",
                                   "experiments/shared_loop/panel.py","experiments/working_memory/train.py",
                                   "experiments/working_memory/integrity.py","looplora/shared_loop/vllm.py"),
                   inputs={k:meta[k] for k in ("part","rows_sha256","prefixes_sha256","base_sha256","decoding",
                                               "looplora_sha256","limits")},
                   stages={str(i):list(labels(arm,i,len(rows))) for i in stages(arm,len(rows))},
                   weights={},folded={})
    for i in range(1,len(rows)+1):
        marker = p.read(path/f"stage-{i}.json")
        if (marker["signature"] != seal or marker["stage"] != i
                or marker["statistics"] != training["stages"][str(i)]
                or marker["statistics"]["task"] != list(rows)[i-1]
                or bool(marker["folded_qv"]) != (arm != "lag")):
            raise ValueError("Wrong Q/V checkpoints.")
        binding["weights"][str(i)] = marker["sha256"]
        binding["folded"][str(i)] = p.digest(marker["folded_qv"])
    cfg = replace(cfg,eval_split="dev",run_dir=str(dest))
    cfg.validate()
    return cfg,dest,path,rows,binding


def panel_receipt(panels,binding):
    prefixes = {t:[r["prefix_sha256"] for r in group.receipts] for t,group in panels.items()}
    if (list(panels) != binding["order"] or p.digest(prefixes) != binding["inputs"]["prefixes_sha256"]
            or len(set(v for items in prefixes.values() for v in items)) != sum(map(len,prefixes.values()))):
        raise ValueError("Inconsistent panel or repeated dev input.")
    return p.digest({k:q.receipts for k,q in panels.items()})


def shared_digest(shared):
    return p.digest({name:{k:tensor_hash(v) for k,v in group.items()} for name,group in shared["layers"].items()})


def hybrid_weights(engine,bank):
    """Reconstruct mixed SD weights independently from the pristine checkpoint."""
    from safetensors import safe_open
    if engine.config.method != "sd_lora":
        raise ValueError("Only SD-LoRA has mixed host factors.")
    result = {}
    with safe_open(engine.weights,framework="pt",device="cpu") as weights:
        for name,state in bank.items():
            _,index,key = name.split(".")
            raw = f"model.layers.{index}.self_attn.{key}.weight"
            if engine.config.model == "inkling":
                target = {"q_proj":"wq_du","v_proj":"wv_dv"}[key]
                raw = f"model.llm.layers.{index}.attn.{target}.weight"
            w = weights.get_tensor(raw).cuda()
            result[name] = tensor_hash(merged(w,state,"sd_lora"))
    return result


def verify_counts(model,arm,group,calls):
    if arm == "protect-sd-lora":
        if calls:
            raise ValueError("Unexpected Lag projections.")
    elif (calls.get("forwards",0) <= 0 or calls.get("tokens",0) < len(group.rows)
            or calls.get("projections") != {"ouro":48,"inkling":24}[model]):
        raise ValueError("Missing or inconsistent physical Q/V calls.")


def install(engine,runner,worker,cell,weights):
    bank,shared,source = cell
    if engine.engine.llm_engine.has_unfinished_requests():
        raise ValueError("Pending requests across interventions.")
    if bank is not None:
        engine.restore(bank)
    expected = hybrid_weights(engine,bank) if source=="hybrid" else weights[source]
    actual = worker_weights(runner,engine.config.model)
    if expected != actual:
        raise ValueError("Wrong physical Q/V weights for the intervention.")
    worker.load(shared)
    return dict(host=source,qv=p.digest(actual),shared=shared_digest(shared))


def check_stage(data,binding,j,panels,previous):
    """All stage-invariant checks are repeated at resume and when creating the CPU report."""
    if data.get("payload_sha256") != p.digest({k:v for k,v in data.items() if k!="payload_sha256"}):
        raise ValueError("Intervention payload differs from the committed stage.")
    arm,model,n = binding["arm"],binding["model"],len(binding["order"])
    tasks = binding["order"][:j]
    cells = labels(arm,j,n)
    out,proofs = data["outputs"],data["proofs"]
    if (data["signature"] != p.digest(binding) or data["stage"] != j or data["task"] != tasks[-1]
            or set(out) != set(cells) or set(proofs) != set(cells) or not data["seconds"] > 0):
        raise ValueError("Incomplete stage or incompatible intervention.")
    replay_check(out,cells[0],previous,tasks)
    for label in cells:
        proof = proofs[label]
        if set(out[label]) != set(tasks) or set(proof["calls"]) != set(tasks):
            raise ValueError("Earlier or current task output missing.")
        for t in tasks:
            verify_counts(model,arm,panels[t],proof["calls"][t])
            if len(out[label][t]) != len(panels[t].rows):
                raise ValueError("Wrong number of generation results.")
        source = proof["host"]
        if source in ("entry","end"):
            if proof["qv"] != binding["folded"][str(j-int(source=="entry"))]:
                raise ValueError("Changed host witness.")
        elif source == "base":
            if proof["qv"] != binding["base_qv"]:
                raise ValueError("Intervention failed to restore the base.")
        elif source != "hybrid" or arm not in SD:
            raise ValueError("Unknown hybrid host.")
    for k in ("qv","shared"):
        if proofs[cells[0]][k] != proofs["replay"][k]:
            raise ValueError("Entry and replay tensors differ.")
    return out[end_cell(arm)]


def variants_from_disk(binding,path,j):
    def read(i):
        state,marker = checkpoint(path,i,binding["training"])
        if (marker["sha256"] != binding["weights"][str(i)]
                or p.digest(marker["folded_qv"]) != binding["folded"][str(i)]):
            raise ValueError("Changed checkpoint during evaluation.")
        return state,marker["folded_qv"]
    arm = binding["arm"]
    after,end = read(j)
    before,entry = read(j-1) if arm != "lag" else (None,None)
    return variants(arm,j,len(binding["order"]),before,after), {"entry":entry,"end":end}


@torch.inference_mode()
def collect(model,bench,arm):
    cfg,dest,path,rows,binding = inputs(model,bench,arm)
    if p.digest(binding) != os.environ.get("LOOPLORA_ROLLBACK"):
        raise ValueError("Different release, inputs or implementation.")
    dest.mkdir(parents=True,exist_ok=True)
    engine = engine_for(cfg,len(rows))
    runner,versions = sd._runtime(engine,cfg)
    _,worker = attach(engine,cfg,p.treatment(arm).kind,p.RANK)
    pristine = worker_weights(runner,model)
    panels = sd.prepare(engine,rows)
    binding.update(versions=versions,base_qv=p.digest(pristine),tokens=panel_receipt(panels,binding))
    signature = p.digest(binding)
    previous,hashes = None,{}
    for j in stages(arm,len(rows)):
        target = dest/f"stage-{j}.json"
        if target.exists():
            data = p.read(target)
        else:
            start = monotonic()
            states,weights = variants_from_disk(binding,path,j)
            weights["base"] = pristine
            tasks = list(rows)[:j]
            outputs,proofs = {},{}
            for key,cell in states.items():
                evidence = install(engine,runner,worker,cell,weights)
                outputs[key],counters = {},{}
                for task in tasks:
                    group = panels[task]
                    outputs[key][task] = [
                        rec | {"id":ref["id"],"prefix_sha256":ref["prefix_sha256"]}
                        for rec,ref in zip(sd._generate(engine,task,group),group.receipts,strict=True)]
                    counters[task] = worker.check()
                    verify_counts(model,arm,panels[task],counters[task])
                proofs[key] = evidence | dict(calls=counters)
            data = dict(signature=signature,stage=j,task=tasks[-1],outputs=outputs,proofs=proofs,
                        seconds=monotonic()-start)
            data["payload_sha256"] = p.digest(data)
            check_stage(data,binding,j,panels,previous)
            run.write_json(target,data)
            run.event("rollback",model=model,bench=bench,arm=arm,stage=j,seconds=data["seconds"])
        previous = check_stage(data,binding,j,panels,previous)
        hashes[str(j)] = run.dataset_hash(target)
    run.write_json(dest/"complete.json",dict(signature=signature,binding=binding,stages=hashes))

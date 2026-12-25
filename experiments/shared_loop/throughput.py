"""Dev-only vLLM throughput measurement. Never imports the test evaluator to run a score."""
from collections import Counter
from contextlib import contextmanager
import os
from statistics import fmean
from threading import Event, Thread
import time
from unittest.mock import patch

from looplora.shared_loop.serving import generate_queued
from . import protocol as p

ROOT = p.ROOT/"throughput"
ARMS = ("lag-sd-lora", "protect-sd-lora")
COPIES = 4


def sequence(model, arm):
    if model not in p.MODELS or arm not in ARMS:
        raise ValueError("Unregistered speed comparison.")
    first = ["original", "pool"]
    if model == "inkling":
        first.insert(1 if arm == ARMS[0] else 2, "task")
    return first + first[::-1]


def dispatch(engine, data, mode):
    if mode == "original":
        return [x for prompts, cap in data for x in engine._completions(prompts, cap)]
    if mode == "task":
        return [x for prompts, cap in data for x in generate_queued(engine, prompts, [cap]*len(prompts))]
    if mode == "pool":
        return generate_queued(engine, [q for prompts, _ in data for q in prompts],
                               [cap for prompts, cap in data for _ in prompts])
    raise ValueError(mode)


@contextmanager
def observe(scheduler, one_token_steps=None):
    """Count scheduled requests before model execution, including prefill and decode."""
    hist = Counter()
    original = scheduler.schedule

    def counted(*args, **kwargs):
        step = original(*args, **kwargs)
        if step.total_num_scheduled_tokens:
            count = len(step.num_scheduled_tokens)
            hist[count] += 1
            if one_token_steps is not None and count == step.total_num_scheduled_tokens:
                one_token_steps[count] += 1
        return step

    with patch.object(scheduler, "schedule", counted):
        yield hist


def occupancy(hist):
    steps = sum(hist.values())
    if steps < 1 or any(not 1 <= k <= 128 or int(v) != v or v <= 0 for k,v in hist.items()):
        raise ValueError("Missing or invalid vLLM scheduler counts.")
    return dict(steps=steps, requests_per_step=sum(k*v for k,v in hist.items())/steps,
                small_pct=100*sum(v for k,v in hist.items() if k<=16)/steps, full_pct=100*hist.get(128,0)/steps)


def fingerprints(tokenizer, outputs, limits):
    rows = []
    for item, cap in zip(outputs, limits, strict=True):
        ids, stop = list(item.token_ids), item.finish_reason
        if (not 0 < len(ids) <= cap or stop not in ("stop","length")
                or (stop == "length" and len(ids) != cap)):
            raise ValueError("Unexpected vLLM termination.")
        text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        rows.append((p.digest(ids), p.digest(text), stop, len(ids)))
    return rows


def capture(tokenizer, outputs, limits):
    """Keep private, post-timer token IDs for CPU regrading. Public receipts omit runs."""
    return dict(outputs=fingerprints(tokenizer, outputs, limits),
                generated_ids=[list(o.token_ids) for o in outputs])


def differences(left, right):
    return {name+"_changes":sum(x[i]!=y[i] for x,y in zip(left, right, strict=True))
            for i,name in enumerate(("token", "text", "stop"))}


def verify_device(nv,handle):
    if {row.pid for row in nv.nvmlDeviceGetComputeRunningProcesses(handle)} != {os.getpid()}:
        raise RuntimeError("Expected an exclusive in-process vLLM worker on the leased GPU.")


def verify_steps(model,arm,calls,steps,size):
    if arm == "protect-sd-lora":
        if calls:
            raise ValueError("Unexpected shared projections.")
    elif (calls.get("projections") != {"ouro":48,"inkling":24}[model] or calls.get("tokens",0) < size
          or calls.get("forwards") != steps):
        raise ValueError("vLLM steps and complete native-depth Lag passes disagree.")


def plan(model, bench, arm):
    from . import rollback
    cfg,_,path,rows,binding = rollback.inputs(model,bench,arm)
    if ((cfg.eval_batch, cfg.vllm_max_num_seqs, cfg.vllm_max_num_batched_tokens) != (64,128,8192)
            or cfg.eval_split != "dev" or binding["inputs"]["part"] != "tune"):
        raise ValueError("This protocol needs the original grouping and development tuning subset.")
    key = str(len(rows))
    profile = dict(model=model,bench=bench,arm=arm,versions_plan=p.digest(binding),
                   weights=binding["weights"][key],folded=binding["folded"][key],training=binding["training"],
                   copies=COPIES,unique=sum(map(len,rows.values())),order=sequence(model, arm),
                   limits={t:p.run.EVAL_TOKENS[t] for t in rows},
                   sources=p.sources("experiments/shared_loop/throughput.py",
                                     "experiments/shared_loop/throughput_runner.py",
                                     "experiments/shared_loop/evaluate.py","looplora/shared_loop/serving.py"))
    return cfg,path,rows,binding,profile


@contextmanager
def samples(nv,handle):
    readings,err = [],[]
    stop = Event()
    def observe_device():
        try:
            while not stop.wait(.25):
                if len(readings)%16==0:
                    verify_device(nv,handle)
                readings.append((time.monotonic(), nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                                 nv.nvmlDeviceGetPowerUsage(handle)/1000))
        except Exception as exc:
            err.append(exc)
    observer = Thread(target=observe_device, daemon=True)
    observer.start()
    try:
        yield readings
    finally:
        stop.set()
        observer.join()
        if err:
            raise err[0]


def timed(engine,worker,mode,data,limits,nv,handle):
    import torch
    core = engine.engine.llm_engine
    if core.has_unfinished_requests():
        raise RuntimeError("Unfinished requests before timing.")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    verify_device(nv,handle)
    single = Counter()
    with observe(core.engine_core.engine_core.scheduler, single) as hist, samples(nv,handle) as device:
        start, cpu = time.monotonic(), time.process_time()
        outputs = dispatch(engine,data,mode)
        torch.cuda.synchronize()
        seconds, cpu_seconds = time.monotonic()-start, time.process_time()-cpu
    peak = torch.cuda.max_memory_allocated()/2**20
    verify_device(nv,handle)
    counters = worker.check()
    if core.has_unfinished_requests() or not device:
        raise RuntimeError("Incomplete timing window.")
    saved = capture(engine.tokenizer, outputs, limits)
    stats = dict(seconds=seconds, cpu_seconds=cpu_seconds, peak_allocated_mib=peak, samples=len(device),
                 gpu_pct=fmean(v[1] for v in device), power_w=fmean(v[2] for v in device),
                 max_sample_gap=max(b-a for a,b in zip([start]+[v[0] for v in device],
                                                       [v[0] for v in device]+[start+seconds])))
    return dict(mode=mode, stats=stats, scheduled={str(k):v for k,v in hist.items()},
                single={str(k):v for k,v in single.items()}, calls=counters, **saved)


def one_token(engine, worker, groups):
    """Warm engine, then time 32 serial one-token requests. Excludes tokenization."""
    import torch
    ids = sorted([p for group in groups.values() for p,_ in group.pairs], key=len)
    engine._completions([ids[0], ids[-1]], 1)
    torch.cuda.synchronize()
    worker.check()
    durations = []
    for i in range(32):
        q = ids[(len(ids)-1)*i//31]
        start = time.monotonic()
        sample, = engine._completions([q],1)
        torch.cuda.synchronize()
        durations.append((len(q),1000*(time.monotonic()-start)))
        if len(sample.token_ids) != 1:
            raise ValueError("Incomplete one-token probe.")
    worker.check()
    return durations


def collect(model, bench, arm, index):
    import pynvml as nv
    import torch
    from experiments.working_memory.train import checkpoint
    from looplora.shared_loop.vllm import attach, engine_for
    from . import rollback as rb, sd_intervention as sd
    from .evaluate import restore

    cfg,path,rows,binding,profile = plan(model,bench,arm)
    if p.digest(profile) != os.environ["LOOPLORA_THROUGHPUT"]:
        raise ValueError("Different model or speed protocol.")
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(index)
    with torch.inference_mode():
        engine = engine_for(cfg,len(rows))
        runner,versions = sd._runtime(engine,cfg)
        _,worker = attach(engine,cfg,p.treatment(arm).kind,p.RANK)
        groups = sd.prepare(engine,rows)
        receipt = rb.panel_receipt(groups,binding)
        state,marker = checkpoint(path,len(rows),binding["training"])
        if marker["sha256"] != profile["weights"] or p.digest(marker["folded_qv"]) != profile["folded"]:
            raise ValueError("Changed final Q/V archive.")
        restore(engine,runner,worker,cfg,state,marker,True)
        data = [([q for q,_ in g.pairs]*COPIES,profile["limits"][task]) for task,g in groups.items()]
        limits = [cap for prompts,cap in data for _ in prompts]
        latency = one_token(engine,worker,groups)
        # Exercise each API up to the actual concurrent request limit.
        for mode in dict.fromkeys(profile["order"]):
            dispatch(engine, [(prompts[:128],min(cap,3)) for prompts,cap in data], mode)
            worker.check()
        record = dict(profile=profile, gpu=index, hardware=torch.cuda.get_device_name(0), inputs=receipt,
                      prompt_tokens=sum(len(q) for prompts,_ in data for q in prompts), versions=versions,
                      latency=latency, runs=[])
        for i,mode in enumerate(profile["order"],1):
            result = timed(engine,worker,mode,data,limits,nv,handle)
            active = occupancy({int(k):v for k,v in result["scheduled"].items()})
            occupancy({int(k):v for k,v in result["single"].items()})
            verify_steps(model,arm,result["calls"],active["steps"],len(limits))
            record["runs"].append(result)
            p.run.event("serving",repeat=i,mode=mode,**result["stats"],**active)
        record["sha256"] = p.digest(record)
        (ROOT/model/bench/arm).mkdir(parents=True,exist_ok=True)
        p.run.write_json(ROOT/model/bench/arm/"complete.json",record)
    nv.nvmlShutdown()

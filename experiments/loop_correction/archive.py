"""Offline audit and text-free evidence for each complete budget. Never read test splits."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import re

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.long_training_retention.measure import grade, token_key
from looplora.crg_scoring import _parse_matrix, score_crg_example
from looplora.training import prompt_ids
from .deploy import checkpoint, manifest
from .evaluate import verify_file, check_vllm, select
from .prefix import root, load_prefix, validate_steps, SOURCE
from .train import audit_boundary, read_tip, validate_probes


RECORDS = Path(__file__).resolve().parent/"report"/"records"


def read(path):
    return json.loads(path.read_bytes())


def output_hash(item):
    # Native Inkling stores the full token list in independently verified generation blocks.
    key = token_key(item)
    require(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key), "Missing generation token ID")
    return key[:16]


def choice_flags(alphabet, eos, target, ids):
    """Supplementary TRACE check on raw token IDs. Do not trim or search the text."""
    require(set(alphabet)==set("ABC") and target in alphabet and ids and
            len(set(alphabet.values()))==3 and eos not in alphabet.values() and eos not in ids[:-1],
            "Unexpected choice label or token sequence")
    code = {alphabet[letter]:i for i,letter in enumerate("ABC",1)}
    choice = code.get(ids[0],0)
    return dict(choice=choice,first_right=int(ids[0]==alphabet[target]),
                stopped=int(bool(choice) and len(ids)==2 and ids[1]==eos))


def choice_alphabet(tok):
    result = {}
    for letter in "ABC":
        ids = tok.encode(letter,add_special_tokens=False)
        require(len(ids)==1 and tok.decode(ids)==letter,"Choice label not a single token")
        result[letter] = ids[0]
    return result


def identity_flags(task, row, response):
    """Use the existing matrix grader to ask whether repeating the input can earn credit."""
    if task not in ("binary_matrix","rotate_matrix"):
        return {}
    x = row["metadata"]["matrix"]
    valid,correct = score_crg_example(task,json.dumps(x),row)
    require(valid, "The original input was not an admissible matrix")
    ok,_ = score_crg_example(task,response,row)
    same = ok and _parse_matrix(response.strip(" \t\r\n"),len(x))==x
    return dict(identity_target=int(correct),identity_output=int(same))


def save_gz(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    tmp.write_bytes(gzip.compress(raw.encode(), compresslevel=6, mtime=0))
    tmp.replace(path)


def read_gz(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def guard_frames(a, b):
    require(a.get("prompts") and all(a[k] == b[k] for k in ("projection","ids","prompts","model","cap","task")),
            "Different targets, weights, prompts or generation budget across engines")


def split_prediction(h, theta, c, before, residual):
    """Separate G(theta - theta_origin) and H(c - c_origin) from the immutable signed rows."""
    n = len(residual)
    require(len(before) == n <= len(h["g"]) and n <= len(h["h"]), "Wrong history cursor")
    gc = h["h"][:n].double() @ c.double().flatten()
    gt = h["g"][:n].double() @ theta.double().flatten()
    depth = gc-before
    shared = gt-(h["origin"][:n].double()-before)
    error = (depth+shared-torch.tensor(residual, dtype=torch.float64)).abs()
    limit = float(error.max()) if n else 0.
    require(limit < 1e-7, "Stage slack cannot be reconstructed from the final summary")
    return dict(shared=shared.tolist(), depth=depth.tolist(), error=limit)


def first_appearances(batches, stage):
    """Use training row indices, never text or labels, to identify repeat exposure."""
    found = set()
    counts = []
    for batch in batches:
        previous = len(found)
        require(batch and all(i+1 == stage for i,_ in batch), "Mixed or misordered task")
        found.update(j for _,j in batch)
        counts.append(len(found)-previous)
    return counts


def ordered_evidence(steps, expected):
    """Check the extra execution records without modifying the optimizer manifest."""
    checks, runs = [], []
    active = False
    previous = None
    pending = False
    pair = None
    for r in steps:
        keys = {"ordered_sha","ordered_pair","ordered_start","ordered_check","peer_micro"}
        if not keys.intersection(r):
            active = False
            continue
        require(keys <= set(r) and r["ordered_sha"]==expected and
                r["peer_micro"]==r["micro"]//2 and
                re.fullmatch(r"[0-3]\+[0-3]", r["ordered_pair"]) and
                r["ordered_pair"][0]!=r["ordered_pair"][2], "Wrong peer execution record")
        g = r["g"]
        if r["ordered_start"]:
            pair = r["ordered_pair"]
            runs.append(dict(start=g,pair=pair,micro=0))
            pending = True
        require((active or r["ordered_start"]) and pair==r["ordered_pair"], "Undeclared peer switch")
        force = r["ordered_start"] or r["stage"]!=previous or g%250==0
        pending |= force
        if force or (pending and r["peer_micro"]):
            require(r["ordered_check"], "Missing single-device comparison")
        if r["ordered_check"]:
            checks.append(g)
            if r["peer_micro"]:
                pending = False
        active,previous = True,r["stage"]
        runs[-1]["end"] = g
        runs[-1]["micro"] += r["peer_micro"]
    return dict(source=expected if runs else None, checks=checks, runs=runs)


def evidence(tag, n, method="ours", *, partial=False):
    from experiments.inflora_scaling import protocol as p
    where = root()/method/tag/str(n)
    plan = p.plan(tag, n)
    keys = [r for r in p.read_csv(p.DOC/"stages.csv") if r["tag"] == tag and int(r["budget"]) == n]
    cfg = read(where/"manifest.json")
    sig = digest(cfg)
    info, _ = load_prefix(tag, n)
    for key, value in dict(schedule=plan.key, prefix=info["state_sha"], tag=tag, budget=n,
                           dependencies=digest(info["dependencies"]), upstream=SOURCE, rank=8, seed=101,
                           method=method, clip_theta=1., objective="terminal_ce", lr=.0003,
                           groups=4, cal_cap=128, metric="identity", rms_limit=.1,
                           optimizer="continuous_adamw", depth=p.settings(tag)[3]).items():
        require(cfg[key] == value, f"Unexpected training field {key}")
    probe = read(where/"check.json")
    validate_probes(probe)
    require(probe["signature"] == sig, "Wrong probe for this run")
    tip = read_tip(where, sig)
    steps, extra = tip["steps"], tip["extra"]
    logs = []
    with (where/"events.jsonl").open() as f:
        for line in f:
            if len(logs)+len(info["steps"]) == len(steps) and partial:
                break
            logs.append(json.loads(line))
    require(steps == info["steps"] + logs and tip["g"] == len(steps), "Lost or duplicated train records")
    total = validate_steps(steps, plan.batches[:len(steps)])
    require(total == (tip["examples"], tip["tokens"]), "Exposure mismatch")
    if not partial:
        complete = read(where/"complete.json")
        require(complete["steps"] == digest(steps) and complete["signature"] == sig
                and complete["g"] == len(steps) == len(plan.batches) == cfg["total_steps"]
                and (complete["examples"], complete["tokens"]) == total == (n, p.target(tag, n)),
                "Unsealed or incomplete run")
    h = extra["history"]
    before = torch.zeros(0, dtype=torch.float64)
    stages, prior, tokens, examples = [], 0, 0, 0
    for end, k in plan.ends.items():
        if end > len(steps):
            break
        rec = read(where/f"stage-{k}.json")
        stage_steps = steps[prior:end]
        tokens += sum(r["tokens"] for r in stage_steps)
        examples += sum(r["rows"] for r in stage_steps)
        audit_boundary(end, examples, tokens, rec["task"], plan.batches[prior:end],
                       plan.cal[k-1], keys[k-1])
        require(rec["g"] == end and rec["tokens"] == tokens and rec["examples"] == examples
                and rec["signature"] == sig and rec["audit"] < 1e-7
                and rec["conflicts"] == sum(r.get("conflicts",0) > 0 for r in stage_steps)
                and all(r.get("stage",1) == k for r in stage_steps), "Boundary mismatch")
        if cfg.get("retained_token_layers") and k > 1:
            require(stage_steps[0]["exact_gradient"], "Missing per-stage checkpoint verification")
        if k < len(keys):
            require(rec["cal_ids"] == digest(plan.cal[k-1]) and len(rec["calibration"]) == 4
                    and all(s["answers"] == 32 for s in rec["calibration"]), "Wrong calibration")
        else:
            require(not rec["calibration"], "Calibration after the final task")
        state, weight_key = checkpoint(method,tag,n,k)
        require(weight_key == rec["weights"], "Unexpected model")
        manifest(state, method, extra["keys"], cfg["depth"])
        c = state["c"]
        if k == 1:
            require(not c.count_nonzero(), "Nonzero correction before the first boundary")
        else:
            require(abs(stage_steps[-1]["c_rms"]-float(c.square().mean().sqrt())) < 1e-6,
                    "Coefficient history mismatch")
        parts = []
        for name in state["keys"]:
            branch, = state["factors"][name]["all"]["branches"]
            require(branch["a"].shape[0] == branch["b"].shape[1] == cfg["rank"], "Rank drift")
            parts.extend([branch["a"].flatten(), branch["b"].flatten()])
        theta = torch.cat(parts)
        count = len(before)+sum(r["retained"] for r in rec["calibration"])
        require(count == len(rec["b"]) and h["rho"] == rec["rho"], "Invalid stored history")
        offset = h["h"][len(before):count].double() @ c.double().flatten()
        before = torch.cat((before, offset))
        effect = split_prediction(h, theta, c, before, rec["b"])
        seen = first_appearances(plan.batches[prior:end],k)
        stages.append(dict(rec, recomputed=effect, first_seen=seen,
                           parameters=theta.numel(), coefficients=c.numel(),
                           rms=float(c.square().mean().sqrt()), max_abs=float(c.abs().max())))
        prior = end
    require(len(before) == len(h["b"]) and prior == tip["prior_end"], "Unmatched exit rows")
    if not partial:
        require(torch.equal(c, extra["c"]) and h["b"].tolist() == stages[-1]["b"], "Final weights mismatch")
    execution = ordered_evidence(steps,sha(Path(__file__).with_name("ordered.py")))
    return dict(configuration=cfg, signature=sig, check=probe, trajectory=stages, steps=steps, execution=execution,
                step_hash=digest(steps), partial=partial)


def key_name(tag, n):
    return f"{tag}-{n//1000}k"


def cloud_receipt(done, verified, signature, name):
    uid = done["id"]
    require(done["signature"]==verified["signature"]==signature and done["project"]==verified["project"]=="loora"
            and done["name"]==verified["name"]==name and verified["run_id"]==uid
            and re.fullmatch(r"looplora_[a-f0-9]+",uid)
            and re.fullmatch(r"https://swanlab\.cn/@[\w.-]+/loora/runs/"+uid,done["url"])
            and verified["state"]=="FINISHED" and done["records"]>0
            and verified["metrics"]>0 and verified["scalars"]>=verified["metrics"],"No matching verified run")
    return dict(signature=signature,name=name,run_id=uid,url=done["url"],state="FINISHED",
                records=done["records"],metrics=verified["metrics"],scalars=verified["scalars"])


def check_margins(training, raw, i, k, script):
    history = training["trajectory"]
    cfg = training["configuration"]
    require(1 <= i < k <= len(history), "Invalid calibration dates")
    original, later = history[i-1], history[k-1]
    src = dict(signature=training["signature"], method=cfg["method"], tag=cfg["tag"], n=cfg["budget"],
               task=original["task"], origin=i, k=k, original=original["weights"], evaluated=later["weights"],
               script=script, ids=original["cal_ids"])
    require(raw["source"] == src and digest(raw["groups"]) == raw["digest"]
            and len(raw["groups"]) == len(original["calibration"]) == 4, "Stale calibration oracle")
    cursor = sum(s["retained"] for stage in history[:i-1] for s in stage["calibration"])
    rows = []
    for j, (old,r) in enumerate(zip(original["calibration"], raw["groups"], strict=True), 1):
        require(r["group"] == j and r["answers"] == old["answers"] and r["selected"] == old["selected"]
                and r["covered"] == old["covered"] and r["eos"] == old["selected_eos"]
                and 0 <= r["lost_eos"] <= r["eos"]
                and 0 <= r["lost"]-r["lost_eos"] <= r["selected"]-r["eos"]
                and 0 <= r["changed_competitor"] <= r["selected"]
                and 0 <= r["answers_down"] <= r["covered"], "Unexpected calibration coverage")
        shared = depth = None
        if old["retained"]:
            require(abs(r["reference"]-old["margin"]) < 1e-5
                    and r["predicted"] == later["b"][cursor]
                    and r["fixed_delta"]+1e-10 >= r["actual_delta"], "Wrong calibrated row or prediction")
            shared = later["recomputed"]["shared"][cursor]
            depth = later["recomputed"]["depth"][cursor]
            cursor += 1
        else:
            require(not r["covered"] and all(r[u] is None for u in
                    ("reference","predicted","fixed_delta","actual_delta")), "Unexpected inactive row")
        rows.append(dict(r, shared=shared, depth=depth, origin=i, after=k, task=original["task"]))
    return rows


def oracle(training):
    cfg = training["configuration"]
    path = root()/"margins"/cfg["method"]/cfg["tag"]/str(cfg["budget"])
    last = len(training["trajectory"])
    script = sha(Path(__file__).with_name("margins.py"))
    return [r for i in range(1,last) for k in sorted({i+1,last})
            for r in check_margins(training,read(path/f"stage-{i}-to-{k}.json"),i,k,script)]


def evaluation(tag, n, engine, methods, *, only=None, suffix="", probes=None):
    from experiments.inflora_scaling import evaluate as ev
    from looplora.backends import model_snapshot
    from transformers import AutoTokenizer
    model, _, names, depth = ev.settings(tag)
    dev = ev.inputs(tag, "dev")
    tok = AutoTokenizer.from_pretrained(str(model_snapshot(model)), trust_remote_code=True,
                                        local_files_only=True)
    alphabet = choice_alphabet(tok) if tag.endswith("-trace") and engine=="vllm" else {}
    parent = root()/"eval"/(engine+suffix)
    decoders, entries, by_task = {}, [], {}
    for method in methods:
        panels = ["study"] if engine == "vllm" else ["readouts"]
        last = len(names)
        stages = only if method != "base" else None
        cells = select(last, method, panels, stages)
        if probes:
            require(engine=="native" and method=="ours" and only is None and
                    all(1<=j<k<last for k,j in probes) and
                    len(set(map(tuple,probes)))==len(probes), "Only separate intermediate probes are allowed")
            cells = sorted(cells+list(map(tuple,probes)))
        for k in sorted(set(k for k,j in cells)):
            state, key = checkpoint(method,tag,n,k)
            del state
            folder = parent/method/tag/str(n)/f"stage-{k}"
            folded = None
            for a, j in cells:
                if a != k:
                    continue
                task, rows = names[j-1], dev[j-1]
                header = read(folder/(task+".json"))
                decoder = header["source"]["decoder"]
                if decoder not in decoders:
                    d = read(parent/"decoders"/(decoder+".json"))
                    require(digest(d) == decoder and d["engine"] == engine and d["native"] == ev.code_id()
                            and d["evaluate"] == sha(Path(__file__).with_name("evaluate.py"))
                            and d["deploy"] == sha(Path(__file__).with_name("deploy.py")), "Changed decoder")
                    decoders[decoder] = d
                ids = digest([r["id"] for r in rows])
                src = dict(task=task, position=j, model=key, kind="primary", engine=engine,
                           tag=tag, budget=n, method=method, k=k, depth=depth, decoder=decoder,
                           cap=ev.EVAL_TOKENS[task], ids=ids)
                if engine == "vllm":
                    meta, items = verify_file(folder,src,rows)
                    check_vllm(meta,items,rows,tok)
                else:
                    meta, items = ev.verified(folder,src,rows,digest(src))
                projection = meta["projection_sha256"]
                require(folded is None or projection == folded, "Q/V changed within a stage")
                folded = projection
                require(meta["hardware"] == "NVIDIA A800-SXM4-40GB", "Unmatched hardware")
                prompts = meta["prompts"] if engine == "vllm" else digest(
                    [prompt_ids(tok,row["prompt"],2048-src["cap"]) for row in rows])
                require(by_task.setdefault(task,prompts) == prompts, "Prompt token mismatch")
                values = grade(task, rows, items, meta["score"])
                for dev_row, item, value in zip(rows, items, values, strict=True):
                    value["hash"] = output_hash(item)
                    value.update(identity_flags(task,dev_row,item["prediction"]))
                    if alphabet and task in ("C-STANCE","FOMC"):
                        value.update(choice_flags(alphabet,tok.eos_token_id,dev_row["target"],item["token_ids"]))
                record = dict(method=method, k=k, j=j, task=task, ids=ids, prompts=prompts,
                              hardware=meta["hardware"], device=digest(meta["gpu"])[:12],
                              model=key, projection=projection, cap=src["cap"], decoder=decoder,
                              score=100*meta["score"], texts=meta["texts"], rows_sha256=meta["rows_sha256"],
                              peak=meta["peak"], elapsed=meta["elapsed"], values=values)
                entries.append(record)
    require(len(decoders) == 1, "Multiple evaluation configurations")
    return dict(tag=tag,n=n,engine=engine,decoders=decoders,entries=entries,names=list(names),
                probes=probes or [])


def validate_pair(vllm, native):
    require(all(native[k] == vllm[k] for k in ["tag","n","names"]), "Different suites")
    index = {(r["method"],r["k"],r["j"]):r for r in vllm["entries"]}
    require(len(index) == len(vllm["entries"]), "Duplicate frame in vLLM")
    for r in native["entries"]:
        guard_frames(index[r["method"],r["k"],r["j"]], r)


def format_probe(tag,n,frames,intervention):
    """Recheck the four TRACE exact-match cells in each terminal intervention arm."""
    from experiments.inflora_scaling import evaluate as ev
    from looplora.backends import model_snapshot
    from transformers import AutoTokenizer
    from experiments.loop_correction import intervention as probe
    from .metrics import format_values
    from looplora.scoring import TRACE_EXACT_MATCH_TASKS
    model,bench,names,_ = ev.settings(tag)
    k = len(names)
    require(bench=="trace" and k==8 and intervention["script"]==sha(probe.__file__)
            and intervention["stage"]==k and intervention["tag"]==tag and intervention["n"]==n,
            "Expected a terminal TRACE readout")
    tok = AutoTokenizer.from_pretrained(str(model_snapshot(model)),trust_remote_code=True,local_files_only=True)
    alphabet = choice_alphabet(tok)
    rows = []
    frames = {r["task"]:r for r in frames if r["method"]=="ours" and r["k"]==k}
    for j,(task,dev) in enumerate(zip(names,ev.inputs(tag,"dev"),strict=True),1):
        if task.casefold() not in TRACE_EXACT_MATCH_TASKS:
            continue
        parent,_ = probe.original(probe.parent(tag,n,k),tag,n,k,j,task,dev,intervention["key"])
        ref = frames[task]
        require(parent["rows_sha256"]==ref["rows_sha256"] and parent["source"]["decoder"]==ref["decoder"]
                and parent["prompts"]==ref["prompts"] and parent["projection_sha256"]==ref["projection"],
                "Different main generation")
        arms = {}
        for arm in ("repeat","zero"):
            meta,items = verify_file(probe.files(tag,n,k,arm),probe.source(parent,arm),dev)
            check_vllm(meta,items,dev,tok)
            expected = intervention["rows"][j-1]
            require(meta["projection_sha256"]==intervention["projection"][arm]
                    and meta["prompts"]==ref["prompts"] and meta["hardware"]==ref["hardware"]
                    and task==expected["task"] and expected[arm]==100*meta["score"],
                    "Inconsistent intervention")
            data = grade(task,dev,items,meta["score"])
            if task in ("C-STANCE","FOMC"):
                for r,row,item in zip(data,dev,items,strict=True):
                    r.update(choice_flags(alphabet,tok.eos_token_id,row["target"],item["token_ids"]))
            arms[arm] = dict(scores=[x["value"] for x in data],adjusted=format_values(task,data),
                             digest=meta["rows_sha256"])
        rows.append(dict(task=task,position=j,**arms))
    require(len(rows)==4, "Unexpected TRACE task family")
    return dict(tag=tag,n=n,readout=digest(intervention),rows=rows)


def run(tag, n, sections, methods, partial, output, stages, native_pair=None):
    path = output/key_name(tag,n)
    if "train" in sections:
        train = evidence(tag, n, partial=partial)
        print(tag,n,"training",len(train["trajectory"]),len(train["steps"]),train["step_hash"][:12])
        if not partial:
            save_gz(path/"training.json.gz", train)
    if "vllm" in sections:
        data = evaluation(tag, n, "vllm", ["base","mixed","ours","inflora","fisher"], only=stages)
        print(tag,n,"vllm",len(data["entries"]))
        if not partial:
            save_gz(path/"vllm.json.gz", data)
    if "native" in sections:
        data = evaluation(tag,n,"native",methods,only=stages,probes=native_pair)
        print(tag,n,"native",len(data["entries"]))
        if not partial:
            validate_pair(read_gz(path/"vllm.json.gz"),data)
            save_gz(path/"native.json.gz",data)
    if "formats" in sections:
        panel = read_gz(path/"vllm.json.gz")
        probe = format_probe(tag,n,panel["entries"],read_gz(path/"readout-8.json.gz"))
        print(tag,n,"format checks",len(probe["rows"]))
        if not partial:
            save_gz(path/"formats.json.gz",probe)
    if "margins" in sections:
        train = read_gz(path/"training.json.gz")
        require(train["configuration"]["tag"] == tag and train["configuration"]["budget"] == n,
                "Different experiment")
        rows = oracle(train)
        print(tag,n,"margins",len(rows))
        if not partial:
            save_gz(path/"margins.json.gz",dict(signature=train["signature"], rows=rows))
    if "cloud" in sections:
        name = "ours-"+key_name(tag,n)
        folder = root()/"swanlab"/name
        signature = read_gz(path/"training.json.gz")["signature"]
        receipt = cloud_receipt(read(folder/"complete.json"),read(folder/"verified.json"),signature,name)
        print(tag,n,"checked",receipt["scalars"],"SwanLab values")
        if not partial:
            save_gz(path/"cloud.json.gz",receipt)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("n", type=int)
    cli.add_argument("--sections", nargs="+", choices=["train","vllm","native","margins","cloud","formats"], default=["train","vllm"])
    cli.add_argument("--methods", nargs="+", default=["ours"])
    cli.add_argument("--output", type=Path, default=RECORDS)
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--stages", nargs="+", type=int)
    cli.add_argument("--native-pair", action="append", nargs=2, type=int, metavar=("STAGE","TASK"))
    args = cli.parse_args()
    require(not args.stages or args.partial, "Stage filters are only permitted for a partial audit")
    require(not args.native_pair or "native" in args.sections, "No native section for extra observations")
    run(**vars(args))

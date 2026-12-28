"""Seal numeric, token-free records. Loading Git records does not import model or CUDA code."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import generate, positions, analysis, risk

RECORDS = generate.HERE / "records"
SPLITS = {"train":1600,"dev":256}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(a,b,atol=0.):
    check((np.ndim(b)==0 or a.shape == b.shape) and np.allclose(a,b,rtol=1e-7,atol=atol),
          "Changed directional or history estimate")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def grade_sha(flags):
    x = np.asarray(flags)
    check(x.ndim == 1 and len(x)>0 and np.isin(x,(0,1)).all(),"Expected binary grades")
    return sha256(x.astype(np.uint8).tobytes()).hexdigest()


def checked_grades(cell,labels):
    check(cell["n"]==len(labels) and cell["correct"]==int(np.sum(labels)) and
          cell["pass_sha"]==grade_sha(labels), "Changed training-pool pass mask")


def grade_receipts(arm,gen,inputs):
    """Reopen the original generations independently of the intervention panels."""
    from experiments.long_training_retention.measure import unpack, grade
    for cell in gen["cells"]:
        k,i,task=cell["k"],cell["i"],cell["task"]
        folder=generate.generation_folder(arm,k,"train")
        meta=read(folder/(task+".json"))
        check(cell["output"]==meta["sha256"] and cell["driver"]==meta["driver"],
              "Different source for ordered training grades")
        outputs=unpack(meta,(folder/(task+".jsonl.gz")).read_bytes())
        graded=grade(task,inputs[i-1],outputs,meta["score"])
        check(all(row["value"] in (0,100) for row in graded),"Unexpected partial grade")
        flags=[int(row["value"]==100) for row in graded]
        cell["pass_sha"]=grade_sha(flags)
        checked_grades(cell,flags)


def read(path):
    return json.loads(path.read_bytes())


def write(path, body):
    path.parent.mkdir(parents=True,exist_ok=True)
    data = json.dumps(body, ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+"\n"
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        out.write(data)
    Path(out.name).replace(path)


def bundle(path, panels):
    check(set(panels) == set(range(1,10)), "Require all nine tasks")
    forbidden = {"emitted","target","token_ids","prompt","prediction","third","fourth","c","y","rival",
                 "second3","second4","new_third","new_fourth","new_second3","new_second4"}
    check(not any(forbidden.intersection(d) for d in panels.values()), "Raw tokens in archive")
    data = {f"{i}_{key}":arr for i,d in panels.items() for key,arr in d.items()}
    check(not any(a.dtype.hasobject for a in data.values()),"Arrays must be pickle free")
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as out:
        np.savez_compressed(out,**data)
    Path(out.name).replace(path)
    return sha(path)


def unpack(path, checksum):
    check(sha(path)==checksum,"Mixed or incomplete numerical file")
    panels = {i:{} for i in range(1,10)}
    with np.load(path,allow_pickle=False) as arrays:
        for key, value in arrays.items():
            i,name = key.split("_",1)
            panels[int(i)][name] = value
    return panels


def check_prompts(d,refs):
    expected=np.array([positions.prompt_group(r["prompt"]).encode() for r in refs],dtype="S64")
    check(np.array_equal(d["group"],expected),"Prompt order or group assignment changed")


def check_deviations(d,raw):
    """Look up the original (q,pos) pairs independently of compact's offset/gather."""
    check(np.array_equal(d["word"],(raw["first"]<raw["length"]) & (raw["emitted"]>=0)),
          "Mismatched emitted error mask")
    rows={(int(q),int(p)):j for j,(q,p) in enumerate(zip(raw["q"],raw["pos"],strict=True))}
    check(len(rows)==len(raw["q"]),"Repeated answer position")
    for t,q in zip(*np.where(d["word"][1:]),strict=True):
        j=rows[q,d["first"][t+1,q]]
        for name in ("now_gap","on_gap","no_gap"):
            check(d["deviation_"+name][t,q]==raw[name][t,j],"Different error-position advantage")
    valid=d["word"][1:] & d["strict_native"][1:] & d["same_native"][1:]
    check((d["deviation_now_gap"][valid]<0).all(),"Strictly aligned deviations must be native errors")


def validate_panel(i,d,reference):
    scores = d["passed"]
    analysis.risk_set(scores,i)
    check(np.array_equal(scores,reference) and d["first"].shape == scores.shape and
          scores.shape[1] == len(d["length"]) == len(d["group"]), "Unmatched scores or rows")
    check(((d["first"] >= 0) & (d["first"] <= d["length"])).all(),"Invalid divergence")
    check((~d["word"] | (d["first"]<d["length"])).all(),"Error word outside reference")
    q = analysis.ids(d)
    repair,stable = positions.eligible(q,d)
    draw = positions.sample_positions(q,repair,[s.decode() for s in d["group"]])
    check(np.array_equal(repair,d["repair"]) and np.array_equal(stable,d["stable"]) and
          np.array_equal(draw,d["pick"]),"Unexpected selected positions")
    check(d["oo"].shape == (draw.sum(),) and (d["oo"] > 0).all() and
          (d["oo"] >= d["gap"][draw]).all(), "Invalid exit advantage")
    for key in ("nn","no","on"):
        x = d[key]
        gap = d["now_gap" if key == "nn" else key+"_gap"]
        check(x.shape == (10-i,draw.sum()) and np.isfinite(x).all() and np.all(x>=gap),
              "Wrong rival score or dimensions")
    check(np.array_equal(d["nn"]==d["now_gap"], d["current_c"].astype(bool)),"Wrong current rival")
    _,which,pos=analysis.pick_index(d)
    shared=d["word"][1:,which] & (d["first"][1:,which]==pos)
    for key in ("now_gap","on_gap","no_gap"):
        v=d["deviation_"+key]
        check(v.shape==scores[1:].shape and np.isfinite(v).all() and
              (v[~d["word"][1:]]==0).all() and np.array_equal(v[:,which][shared],d[key][shared]),
              "Retrospective and preselected positions disagree")


def validate_calibration(d,cg,split,i,prior,total):
    idx,q,pos = analysis.pick_index(d)
    for x in cg.values():
        check(np.isfinite(x).all(),"Invalid derivative values")
    if not len(idx):
        check(set(cg) == ({"merged_hashed","merged_lowrank"} if total else set()),
              "Empty tasks must not contribute rows")
        if total:
            close(cg["merged_hashed"],prior)
        return prior
    allowed={"q","pos","denom","raw","erosion","hashed","lowrank","merged_hashed","merged_lowrank"}
    if split=="dev":
        allowed.add("local")
    check(set(cg)==allowed,"Unexpected calibration fields")
    check(np.array_equal(q,cg["q"]) and np.array_equal(pos,cg["pos"]) and
          np.array_equal(d["oo"],cg["denom"]) and cg["raw"].shape == (4,len(q),14) and
          (("local" in cg) == (split=="dev")),"Unaligned VJP")
    if split == "dev":
        check(cg["local"].shape == (7,len(q)),"Local control missing")
    t = cg["raw"]
    effects = np.stack([t.sum(0),t[-1]])
    e = -(effects-effects[:,:,[i-1]]) / d["oo"][None,:,None]
    close(e,cg["erosion"])
    check((t[:,:,-1] == 0).all(),"Expected a zero reference matrix")
    rows = risk.centered(risk.hash_rows(i,q,32), np.stack([e.sum(0)*.5,(e[0]-e[1])*.5]))
    close(rows,cg["hashed"], atol=1e-10)
    combined = risk.merge(prior,rows,i,total)
    close(combined,cg["merged_hashed"], atol=1e-10)
    check(cg["lowrank"].shape == cg["merged_lowrank"].shape == (2,33,14),
          "Wrong compressed dimension")
    close(cg["lowrank"][:,:,i-1],0,atol=1e-7)
    return combined


def validate_observations(arm,split,panels,record):
    rec = generate.archive(arm)
    check(record["arm"] == arm and record["train"]["arm"] == arm and
          rec["schedule"] == record["schedule"],"Different training trajectory")
    cells = {(c["k"],c["position"]):c for c in rec["cells"]}
    train = {(c["k"],c["i"]):c for c in record["train"]["cells"]}
    generate.validate(train)
    bits = {}
    for i,d in panels.items():
        for t,labels in enumerate(d["passed"]):
            k = i+t
            check(len(labels)==SPLITS[split], "Different split")
            if split=="train":
                checked_grades(train[k,i],labels)
            else:
                check(np.array_equal(labels,cells[k,i]["pass"]), "Different original pass mask")
            bits[k,i] = labels
        validate_panel(i,d,np.stack([bits[k,i] for k in range(i,11)]))
    generate.validate(bits)
    observed = tuple(map(int,generate.counts(bits)))
    check(observed == tuple(record["train"][split]) and
          (split=="train" or observed == generate.LOST_WON[arm]),"Lost and won totals changed")


def validate_estimates(panels,values,split):
    previous,known,total = None, None, 0
    for i in range(1,10):
        d,cg = panels[i],values[i]
        nonempty = int(d["pick"].any())
        total += nonempty
        previous = validate_calibration(d,cg,split,i,previous,total)
        if not total:
            continue
        after = cg["merged_lowrank"]
        if known is None:
            close(after,cg["lowrank"])
        elif not nonempty:
            close(after,known)
        else:
            before = known[:,:,[i-1]]
            expected = risk.merge(before,np.zeros_like(before),i,total)
            close(after[:,:,[i-1]],expected,atol=1e-6)
        known = after


def filename(arm,split,part):
    return f"{arm}-{split}-{part}.npz"


def load(arm,split,calibration=True,folder=RECORDS):
    doc = read(folder / f"{arm}-probe.json")
    panels = unpack(folder/filename(arm,split,"probe"),doc["files"][split])
    validate_observations(arm,split,panels,doc)
    if not calibration:
        return panels,None
    meta = read(folder / f"{arm}-calibration.json")
    check(meta["probe"]==doc["files"],"Calibration from different panels")
    cg = unpack(folder/filename(arm,split,"calibration"),meta["files"][split])
    validate_estimates(panels,cg,split)
    return panels,cg


def pack_probe(arm,folder):
    from experiments.inflora_scaling import protocol
    from . import probe
    root = generate.root()
    stage = root/"probe"/arm
    record = read(stage/"complete.json")
    gen = read(root/"train"/arm/"complete.json")
    rec = generate.archive(arm)
    inputs={s:protocol.inputs(generate.TAG,s) for s in SPLITS}
    grade_receipts(arm,gen,inputs["train"])
    dev = inputs["dev"]
    check(len(dev)==10 and all(len(xs)==256 for xs in dev),"Incomplete prompt exclusion list")
    excluded = sorted({positions.prompt_group(r["prompt"]) for pool in dev for r in pool})
    write(folder/"dev-prompts.json",excluded)
    cells = {(c["k"],c["position"]):c for c in rec["cells"]}
    train = {(c["k"],c["i"]):c for c in gen["cells"]}
    generate.validate([(c["k"],c["i"]) for c in gen["cells"]])
    check(record["arm"]==arm and len(record["records"])==18 and record["factual"]==10 and
          record["driver"]==probe.driver(),"Incomplete native chain")
    doc = dict(record, schedule=rec["schedule"], train=gen,files={},
               dev_groups=sha(folder/"dev-prompts.json"))
    for split in SPLITS:
        panels = {}
        for item in record["records"]:
            info = item["identity"]
            if info["split"] != split:
                continue
            i = info["i"]
            path = stage / f"{split}-{i}.npz"
            expected = [(train[k,i]["output"] if split=="train" else cells[k,i]["sha256"])
                        for k in range(i,11)]
            check(i not in panels and info["sources"]==expected and
                  info["weights"]=={str(k):cells[k,1]["projection_sha256"] for k in range(1,11)} and
                  info["driver"]==record["driver"] and info["arm"]==arm and sha(path)==item["sha"] and
                  item["calls_checked"]==2*(10-i),"Mismatched hybrid output")
            with np.load(path,allow_pickle=False) as raw:
                source={k:raw[k] for k in raw.files}
                panels[i] = analysis.compact(i,source)
                check_deviations(panels[i],source)
                del source
            check_prompts(panels[i],inputs[split][i-1])
        validate_observations(arm,split,panels,doc)
        doc["files"][split] = bundle(folder/filename(arm,split,"probe"),panels)
    write(folder/f"{arm}-probe.json",doc)
    for split in SPLITS:
        load(arm,split,False,folder)
    print(arm,"verified factual and counterfactual measurements")


def validate_audit(panels,results):
    wanted={p["i"]:p["selected"] for p in panels if p["split"]=="dev" and p["selected"]}
    check(sorted(p["i"] for p in results)==sorted(wanted),"Missing or duplicate VJP check")
    for r in results:
        check(0<r["questions"]<=min(r["rows"],wanted[r["i"]]) and
              r["entries"]==12*r["questions"] and 0<=r["relative"]<5.e-5 and r["seconds"]>0,
              "Wrong batch or coefficient gradient")


def pack_calibration(arm,folder):
    from . import local, calibrate, audit
    root = generate.root()
    stage = root/"calibration"/arm
    info = read(stage/"complete.json")
    local.load(arm)
    step = root/"local"/arm/"complete.json"
    check(info["arm"]==arm and info["program"]==calibrate.driver() and
          info["step"]==sha(step) and len(info["panels"])==18,"Calibration provenance mismatch")
    original = read(folder / f"{arm}-probe.json")
    lookup = {(r["identity"]["split"],r["identity"]["i"]): r for r in original["records"]}
    control = read(root/"audit"/arm/"complete.json")
    check(control["calibration"]==sha(stage/"complete.json") and control["check"]==sha(Path(audit.__file__))
          and control["arm"]==arm,"Different direct gradient verification")
    validate_audit(info["panels"],control["results"])
    doc = dict(info, files={}, probe=original["files"], replay=read(step), audit=control)
    for split in SPLITS:
        panels,_ = load(arm,split,False,folder)
        values = {}
        for r in info["panels"]:
            if r["split"] != split:
                continue
            i = r["i"]
            path = stage / f"{split}-{i}.npz"
            check(i not in values and sha(path)==r["sha"] and
                  lookup[split,i]["sha"]==r["probe"] and r["rows"]==SPLITS[split] and
                  r["selected"]==lookup[split,i]["picked"] and r["backward"]<=r["batches"] and
                  r["extra_dev_vjp"]==(r["backward"] if split=="dev" else 0),
                  "Calibration anchors or compute budget changed")
            with np.load(path,allow_pickle=False) as raw:
                values[i] = {k:raw[k] for k in raw.files}
        validate_estimates(panels,values,split)
        doc["files"][split] = bundle(folder/filename(arm,split,"calibration"),values)
    write(folder/f"{arm}-calibration.json",doc)
    for split in SPLITS:
        load(arm,split,True,folder)
    print(arm,"verified exit VJPs, projected rows and rebased history")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part",choices=("probe","calibration"))
    cli.add_argument("arm",choices=generate.ARMS)
    cli.add_argument("--folder",type=Path,default=RECORDS)
    args = cli.parse_args()
    (pack_probe if args.part=="probe" else pack_calibration)(args.arm,args.folder)

"""Paired local Q/V displacements on the frozen, last-prompt-token dev inputs.

Read training receipts and the independent native zero-adapter witness only.
No model loading, autoregressive outputs, test scores or audit scores are used.
"""
import argparse
import csv
from dataclasses import dataclass
import gzip
import io
import math
from pathlib import Path
from statistics import fmean, median

import torch

from experiments.working_memory.report import csv_file, table
from looplora import run
from looplora.shared_loop.runtime import validate
from .protocol import (BENCHES, CORE, HERE, MODELS, ROOT, digest, order, read, recipe,
                       signature, spec, treatment)

ARMS = (*CORE, "protect-sd-lora")
OUTPUT = HERE / "report"
LABEL = {"lag": "Lag", "lag-lora": "Lag + LoRA", "lag-sd-lora": "Lag + SD-LoRA",
         "lag-inflora": "Lag + InfLoRA", "protect-sd-lora": "仅保护 SD-LoRA"}
ESTIMATES = ("joint", "block", "train")
MEDIANS = ("lag_fraction", "lag_interaction", "host_fraction", "host_interaction",
           "err_joint", "err_block", "err_train")
RANKS = tuple("rho_" + k for k in ESTIMATES)
COUNTS = ("projections", "missing", "missing_host", "better", "tie", "worse")
Pair = tuple[torch.Tensor, torch.Tensor]  # A, B in the product BA


@dataclass(frozen=True)
class Delta:
    host: tuple[Pair, ...]
    current: tuple[Pair, ...]
    previous: tuple[Pair, ...]


def _change(old, new, key):
    """B'A' − BA = (B'−B)A + B'(A'−A), exact at zero displacement."""
    a, b = old["a"].double(), old[key].double()
    aa, bb = new["a"].double(), new[key].double()
    return ((a, bb - b), (aa - a, bb))


def _host(old, new, name, host):
    if not host:
        if old["bank"] is not None or new["bank"] is not None:
            raise ValueError("Unexpected host.")
        return ()
    left, right = old["bank"][name], new["bank"][name]
    if host == "inflora":
        before, after = left["updates"], right["updates"]
        # A projection of rank zero need not have appended any committed update.
        if (len(after)-len(before) not in (0, 1)
                or any(not torch.equal(old_tensor, new_tensor)
                       for i, pair in enumerate(before)
                       for old_tensor, new_tensor in zip(pair, after[i], strict=True))):
            raise ValueError("InfLoRA changed an earlier update.")
        return tuple((a.double(), b.double()) for a, b in after[len(before):])
    before, after = left["all"]["branches"], right["all"]["branches"]
    if host == "lora":
        if len(before) != 1 or len(after) != 1:
            raise ValueError("Expected the single continuous LoRA.")
        return _change(before[0], after[0], "b")
    if host != "sd_lora" or len(after) != len(before)+1:
        raise ValueError("Unexpected SD-LoRA branch count or unknown host.")
    terms = []
    for i, new_dir in enumerate(after):
        c = new_dir["c"].double()
        if i < len(before):
            old_dir = before[i]
            if not all(torch.equal(old_dir[k], new_dir[k]) for k in ("a", "b")):
                raise ValueError("SD-LoRA changed a frozen direction.")
            c = c - old_dir["c"].double()
        # finish_task normalizes each direction once, before export.
        terms.append((new_dir["a"].double(), c * new_dir["b"].double()))
    return tuple(terms)


def difference(old, new, name, host):
    a, b = old["shared"], new["shared"]
    if b["count"] != a["count"] + 1 or a["layers"].keys() != b["layers"].keys():
        raise ValueError("Non-adjacent or incompatible snapshots.")
    h = _host(old, new, name, host)
    if not a["layers"]:
        return Delta(h, (), ())
    x, y = a["layers"][name], b["layers"][name]
    return Delta(h, _change(x, y, "b0"), _change(x, y, "b1"))


def _stack(pairs):
    return torch.cat([a for a, _ in pairs]), torch.cat([b for _, b in pairs], dim=1)


def _inner(s, t):
    if not s or not t:
        return 0.
    a, b = _stack(s)
    c, d = _stack(t)
    return ((b.T @ d) * (a @ c.T)).sum().item()


def _dense(snapshot, name, host, shape):
    """Independent reconstruction, without differencing or cancelling factors first."""
    h, n, l = [torch.zeros(shape, dtype=torch.float64) for _ in range(3)]
    if host:
        bank = snapshot["bank"][name]
        if host == "inflora":
            for a, b in bank["updates"]:
                h.addmm_(b.double(), a.double())
        else:
            for item in bank["all"]["branches"]:
                scale = float(item["c"].item()) if host == "sd_lora" else 1.
                h.addmm_(item["b"].double(), item["a"].double(), alpha=scale)
    layers = snapshot["shared"]["layers"]
    if layers:
        layer = layers[name]
        n.addmm_(layer["b0"].double(), layer["a"].double())
        l.addmm_(layer["b1"].double(), layer["a"].double())
    return h, n, l


def check_dense(old, new, name, host, delta):
    """Recompute every Frobenius product from dense FP64 matrices, one projection at a time."""
    a, b = (delta.current or delta.host)[0]
    shape = (b.shape[0], a.shape[1])
    before, after = (_dense(s, name, host, shape) for s in (old, new))
    h, n, l = (x.sub_(y) for x, y in zip(after, before, strict=True))
    del before
    for parts, dense in zip((delta.host, delta.current, delta.previous), (h, n, l), strict=True):
        if parts:
            u, v = _stack(parts)
            max_err = float((dense - v @ u).abs_().max())
        else:
            max_err = float(dense.abs().max())
        if not max_err <= 2e-12:
            raise ValueError(f"Wrong physical displacement in {name} (max error {max_err}).")
    current = h + n
    direct = (current.square().sum(), (current*l).sum(), l.square().sum())
    now, lag = delta.host + delta.current, delta.previous
    grams = (_inner(now, now), _inner(now, lag), _inner(lag, lag))
    if any(not math.isclose(value, float(ref), rel_tol=1e-10, abs_tol=1e-11)
           for value, ref in zip(grams, direct, strict=True)):
        raise ValueError("Low-rank and dense Frobenius products disagree.")
    # Use the direct differences for the measurements. If two factorizations
    # encode the same weight, an expanded Gram sum can still round below zero.
    return h, n, l


def _ratio(value, scale):
    return value / scale if scale > 0 else None


def _dot(x, y):
    return float((x*y).sum(-1).mean())


def measure(x, maps, history):
    """FP64, uniform over old prompts and all passes. No damping or normalization of the proxies."""
    if x.ndim != 3 or not x.numel() or history.shape != (3,):
        raise ValueError("Expected prompt by pass by feature and three historical moments.")
    x = x.double()
    previous = torch.zeros_like(x)
    previous[:, 1:] = x[:, :-1]
    host, current, lag = maps
    if any(a.ndim != 2 or a.dtype != torch.float64 or a.shape != host.shape
           or a.shape[1] != x.shape[2] for a in maps):
        raise ValueError("Expected three compatible FP64 projection matrices.")
    now = host + current
    h, n = x @ host.T, x @ current.T
    p, q = x @ now.T, previous @ lag.T
    s = n + q
    u, v, c = _dot(p, p), _dot(q, q), 2*_dot(p, q)
    eh, es, chs = _dot(h, h), _dot(s, s), 2*_dot(h, s)
    energy = _dot(p+q, p+q)
    if any(abs(energy - total - cross) > 1.e-11 * max(total, 1.e-15)
           for total, cross in ((u+v, c), (eh+es, chs))):
        raise ValueError("Failed direct output energy check.")
    j0, j1, j01 = float(now.square().sum()), float(lag.square().sum()), float((now*lag).sum())
    aa, ab, bb = float(x.square().mean()), float((x*previous).mean()), float(previous.square().mean())
    h00, h01, h11 = history.double().tolist()
    block = aa*j0 + bb*j1
    joint = block + 2*ab*j01
    train = h00*j0 + h11*j1 + 2*h01*j01
    row = dict(U=u, V=v, C=c, E=energy, E_host=eh, E_shared=es, C_host_shared=chs,
               J00=j0, J01=j01, J11=j1, g00=aa, g01=ab, g11=bb, h00=h00, h01=h01, h11=h11,
               joint=joint, block=block, train=train, lag_fraction=_ratio(v, u+v),
               lag_interaction=_ratio(c, u+v), host_fraction=_ratio(eh, eh+es),
               host_interaction=_ratio(chs, eh+es))
    row.update({"err_"+k: _ratio(abs(row[k] - energy), u+v) for k in ESTIMATES})
    if (not all(t is None or math.isfinite(t) for t in row.values())
            or (j1 == 0. and (v != 0 or c != 0 or block != joint))):
        raise ValueError("Invalid local output or missing-branch identity.")
    return row


def old_prompts(x, stage, projection):
    if (x.ndim != 4 or x.shape[0] % 8 or not 2 <= stage <= x.shape[0]//8
            or not 0 <= projection < x.shape[1]):
        raise ValueError("Incorrect witness or stage index.")
    return x[:8*(stage-1), projection]


def spearman(x, y):
    from scipy.stats import spearmanr
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x,y).statistic)


def _aggregate(rows, key, fn):
    present = [r[key] for r in rows if r[key] is not None]
    return fn(present) if present else None


def summary(rows):
    """One switch. Evaluate ranks on all projections, including those with E=0."""
    good = [(r["err_joint"], r["err_block"]) for r in rows if r["err_joint"] is not None]
    out = dict(projections=len(rows), missing=len(rows)-len(good),
               missing_host=sum(r["host_fraction"] is None for r in rows),
               better=sum(i < j for i,j in good), tie=sum(i == j for i,j in good),
               worse=sum(i > j for i,j in good))
    out.update({key: _aggregate(rows, key, median) for key in MEDIANS})
    for k in ESTIMATES:
        out["rho_"+k] = spearman([r["E"] for r in rows], [r[k] for r in rows])
    return out


def average(switches):
    out = {k:sum(r[k] for r in switches) for k in COUNTS}
    for k in (*MEDIANS,*RANKS):
        out[k] = _aggregate(switches, k, fmean)
        out["n_"+k] = sum(r[k] is not None for r in switches)
    return out


def names(model):
    # Witness.__init__ uses lexical sorting, so layer 10 precedes layer 2.
    indices = {"ouro":range(24), "inkling":range(6,18)}[model]
    return sorted(f"core.{i}.{part}_proj" for i in indices for part in ("q","v"))


def read_stage(folder, seal, stage, statistics):
    marker = read(folder/f"stage-{stage}.json")
    path = folder/f"stage-{stage}.pt"
    if (marker["signature"] != seal or marker["stage"] != stage
            or marker["statistics"] != statistics or marker["sha256"] != run.dataset_hash(path)):
        raise ValueError("Inconsistent stage receipt, experiment or weight digest.")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True), marker["sha256"]


def verify_preflight(archive, release):
    """Project the illustrated archive back to the exact validation.preflight payload."""
    fields = ("steps", "reads", "cosine", "singleton", "probe", "verification")
    raw = {}
    for label, case in archive["cases"].items():
        items = {arm:{k:item[k] for k in fields} for arm, item in case["cases"].items()}
        lag = case["cases"]["lag"]
        if (set(items) != set(ARMS) or digest(lag["layer"]) != lag["verification"]["layer"]
                or lag["layer"]["binding"]["raw"] != lag["probe"]):
            raise ValueError("Layer data do not match the reviewed probe.")
        raw[label] = {"fit":case["fit"], "cases":items}
    seal = digest(raw)
    if seal != release["preflight"] or seal != archive["preflight_sha256"]:
        raise ValueError("Archived preflight is not the released preflight.")
    return seal


def witness(model, bench, preflight):
    from experiments.working_memory.integrity import tensor_hash
    from . import layer_probe, probe
    case = preflight["cases"][f"{model}-{bench}"]["cases"]["lag"]["layer"]
    folder = layer_probe.folder(model, bench)
    proof = read(folder/"witness-native.json")
    path = folder/"witness-native.pt"
    if (not case["passed"] or proof["binding"] != case["binding"]
            or proof["binding"] != layer_probe.binding(model, bench)
            or proof["sha256"] != case["hashes"]["native"] or run.dataset_hash(path) != proof["sha256"]):
        raise ValueError("Unverified zero-adapter physical inputs.")
    capture = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["zero"]
    cfg = recipe(model, bench, "lag", dev=True)
    training = read(folder / "training.json")
    lag, sha = read_stage(folder, signature(cfg, bench, "lag"), 3, training["stages"]["3"])
    decoded = read(folder/"decode.json")
    _, zero = next(probe.states(lag, controls=True))
    layers = zero["shared"]["layers"]
    factors = {k: {name: [tensor_hash(t),tensor_hash(t.bfloat16())] for name,t in layer.items()}
               for k,layer in layers.items()}
    if (sha != decoded["binding"]["checkpoint"] or zero["bank"] is not None or sorted(layers) != names(model)
            or any(layer[k].count_nonzero() for layer in layers.values() for k in ("b0","b1"))
            or digest(factors) != capture["factors"]):
        raise ValueError("The activation source differs from the frozen backbone.")
    x = capture["x"]
    tasks = order(recipe(model, bench, "lag"), bench)
    if (x.shape != (8*len(tasks),len(layers),cfg.train_depth,MODELS[model][0])
            or x.dtype != torch.bfloat16 or not torch.isfinite(x).all()):
        raise ValueError("Unexpected endpoint panel.")
    return x, {"sha256":proof["sha256"], "prompts":decoded["prompts"], "projection_order":names(model),
               "shape":list(x.shape), "order":tasks, "zero_factors":capture["factors"]}


def validate_state(state, model, arm, stage, stats):
    target = treatment(arm)
    shared, bank = state["shared"], state["bank"]
    keys = set(names(model))
    if (shared["kind"] != target.kind or shared["count"] != stage or shared["seed"] != 11
            or shared["rank"] != 5 or (set(shared["layers"]) != (keys if target.kind == "lag" else set()))
            or ((bank is None) != (target.host is None)) or (bank is not None and set(bank) != keys)):
        raise ValueError("Different host, stage, shared module or Q/V key set.")
    validate(shared["moments"], keys)
    if target.host == "sd_lora":
        for entry in bank.values():
            branches = entry["all"]["branches"]
            if (len(branches) != stage or [b["c"].item() for b in branches] != stats["amplitudes"]
                    or any(abs(_inner(((b["a"].double(), b["b"].double()),),
                                      ((b["a"].double(), b["b"].double()),))-1) > 2.e-6
                           for b in branches)):
                raise ValueError("Uncommitted or inconsistent SD-LoRA amplitude/direction.")


@torch.no_grad()
def trajectory(model, bench, arm, x, identity, release):
    cfg = recipe(model, bench, arm)
    folder = Path(cfg.run_dir)
    config = read(folder/"config.json")
    tasks = identity["order"]
    training = read(folder/"training.json")
    seal = release["plans"][f"{model}-{bench}-{arm}"]["signature"]
    if (training["signature"] != seal or seal != signature(cfg,bench,arm)
            or digest(config) != digest(spec(cfg,bench,arm) | {"signature":seal}) or config["order"] != tasks
            or set(training["stages"]) != set(map(str,range(1,len(tasks)+1)))):
        raise ValueError("Incomplete trajectory or changed training protocol.")
    host = treatment(arm).host
    rows, switches, hashes = [], [], []
    before = None
    for stage, task in enumerate(tasks, 1):
        stats = training["stages"][str(stage)]
        after, sha = read_stage(folder, seal, stage, stats)
        validate_state(after, model, arm, stage, stats)
        if stats["task"] != task or stats["count"] != stage:
            raise ValueError("Incorrect stage order.")
        hashes.append(sha)
        if before is not None:
            details = dict(model=model, bench=bench, arm=arm, stage=stage, task=task,
                           old_prompts=8*(stage-1), passes=cfg.train_depth)
            changes = []
            for j, name in enumerate(identity["projection_order"]):
                delta = difference(before, after, name, host)
                maps = check_dense(before, after, name, host, delta)
                record = measure(old_prompts(x,stage,j), maps, before["shared"]["moments"][name])
                if ((not delta.host and (record["E_host"] or record["C_host_shared"]))
                        or (not delta.previous and (record["V"] or record["C"] or record["E_shared"]))):
                    raise ValueError("Inactive host or shared module produced a nonzero variation.")
                del maps
                changes.append(details | {"projection":name} | record)
            switches.append(details | summary(changes))
            rows.extend(changes)
        before = after
    return rows, switches, dict(model=model, bench=bench, arm=arm, switches=len(switches)) | average(switches), hashes


def compressed_csv(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return gzip.compress(stream.getvalue().encode(), compresslevel=9, mtime=0)


def publish(rows, switches, estimates, evidence):
    if (len(rows) != 5760 or len(switches) != 160 or len(estimates) != 20
            or len({tuple(r[k] for k in ("model","bench","arm","stage","projection")) for r in rows}) != len(rows)
            or sum(len(v) for v in evidence["weights"].values()) != 180):
        raise ValueError("Incomplete fixed-input comparison.")
    (OUTPUT/"fixed-projections.csv.gz").write_bytes(compressed_csv(rows))
    csv_file(OUTPUT/"fixed-switches.csv", switches)
    csv_file(OUTPUT/"fixed-summary.csv", estimates)
    run.write_json(OUTPUT/"fixed-sources.json",evidence)
    lines = ["# 冻结底座同一输入上的局部投影变化",
             "[检验方案与公式](../../../docs/studies/cross-loop-operators/fixed-inputs.md) · "
             "[分组汇总](fixed-summary.csv) · [逐次切换](fixed-switches.csv) · "
             "[逐个投影，gzip](fixed-projections.csv.gz) · [来源与权重摘要](fixed-sources.json)",
             "使用预检调参片每项 8 个提示的末位置和所有轮次。只取切换前已学任务。"
             "每次切换的已训练权重均施加在相同的冻结底座输入上。5,760 个投影变化分别以低秩内积和显式 FP64 "
             "稠密矩阵复核，直接在旧输入上计算输出能量 E。表中没有测试分数或生成结果。",
             "上轮占比为 V / (U + V)，两轮交叉为 C / (U + V)。原方法占比和组合交叉按 ΔH 与新增分支的变化另算。"
             "交叉项为负表示变化相消。各项先对投影取中位数，再对切换取均值。均为比值，1 对应 100%。",
             "三个估计误差均为 |估计值 − E| / (U + V)。联合与分块使用同一冻结输入，只有前者含交叉项。"
             "历史估计使用切换前的真实训练统计。三者均只算未加阻尼的分子。同行列出联合误差比同输入分块"
             "更小、相等、更大的投影次数。ρ 为每次切换内 E 与估计值的投影 Spearman 相关，再对切换取均值。",
             "这些数值只描述局部线性映射。输入为冻结底座，未传播到下一层。此处不估计移除交叉项重新训练后的成绩。"]
    def fmt(r,k):
        return "—" if r[k] is None else f"{r[k]:.4f}"
    for m in MODELS:
        for b in BENCHES:
            group = [r for r in estimates if (r["model"],r["bench"]) == (m,b)]
            lines.append("## "+m.capitalize()+" · "+b.upper())
            lines.append(table(["方法","上轮占比","两轮交叉","原方法占比","组合交叉","缺失，轮次 / 组合"],
                               [[LABEL[r["arm"]], *[fmt(r,k) for k in MEDIANS[:4]],
                                 f"{r['missing']} / {r['missing_host']}"] for r in group]))
            lines.append(table(["方法","联合误差","分块误差","历史误差","更小 / 相等 / 更大","ρ 联合","ρ 分块","ρ 历史"],
                               [[LABEL[r["arm"]], *[fmt(r,k) for k in MEDIANS[4:]],
                                 f"{r['better']} / {r['tie']} / {r['worse']}",*[fmt(r,k) for k in RANKS]]
                                for r in group]))
    (OUTPUT/"fixed-inputs.md").write_text("\n\n".join(lines)+"\n")


def check_batch_order(m, b, release):
    from . import report, runner
    orders = set()
    for arm in ARMS:
        if m == "ouro":
            path = ROOT/m/b/arm/"training.json"
            runner.verify_strict(path)
            runner.strict_start(path, release["plans"][f"{m}-{b}-{arm}"]["signature"], digest(release))
        orders.add(report.inspect_training(m,b,arm)["batch_order"])
    if len(orders) != 1:
        raise ValueError("The treatments did not receive identical batches.")
    return orders.pop()


def compute_case(m, b, release):
    archive = read(OUTPUT/"preflight.json")
    verify_preflight(archive, release)
    x, identity = witness(m, b, archive)
    identity["batch_order"] = check_batch_order(m, b, release)
    grouping = {}
    for arm in ARMS:
        grouping[arm] = trajectory(m, b, arm, x, identity, release)
        print(m, b, arm, len(grouping[arm][0]), "projections checked", flush=True)
    return identity, grouping


def main(workers=1):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    if not 1 <= workers <= 4:
        raise ValueError("Use one to four CPU workers.")
    filename = f"release-{digest(sorted(ARMS))[:16]}.json"
    release = read(ROOT/filename)
    if (release != read(OUTPUT/filename) or release["preflight"] != read(OUTPUT/"preflight.json")["preflight_sha256"]
            or any(not (ROOT/m/b/a/"training.json").exists() for m in MODELS for b in BENCHES for a in ARMS)):
        raise ValueError("Require the archived launch receipt and all 20 completed training records.")
    evidence = dict(release=digest(release), inputs={}, weights={})
    rows, switches, estimates = [], [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = {(m,b):pool.submit(compute_case,m,b,release) for m in MODELS for b in BENCHES}
        for (m,b),future in jobs.items():
            label = f"{m}-{b}"
            identity, results = future.result()
            evidence["inputs"][label] = identity
            for arm, (detail,changes,record,hashes) in results.items():
                rows.extend(detail)
                switches.extend(changes)
                estimates.append(record)
                evidence["weights"][f"{label}-{arm}"] = hashes
    publish(rows,switches,estimates,evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=1)
    main(parser.parse_args().workers)

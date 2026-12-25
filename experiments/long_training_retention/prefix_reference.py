"""Compare InfLoRA acquisition with mixed LoRA trained on only the same task prefix."""

import csv
import gzip
import hashlib
import io
import json
from math import isclose
from zipfile import ZipFile

import numpy as np

from .analysis import CRG, DRAWS, clustered, extract, load_table
from .catalog import digest, require
from .measure import write_csv
from .paired_history import (
    REPORT,
    REVISION,
    STUDY,
    blob,
    cell,
    contributions,
    groups,
    records,
    verify,
)
from .tables import table

TAG = "ouro-crg"
ORDER = (4000, 16000, 64000, 128000, 256000)
OUT = REPORT / "learning-gaps"
FIELDS = ("M_C", "C_A", "A_P", "M_P")
REFS = ("M", "C", "A", "P")


def contrasts(scores, *, last=False):
    require(
        scores.ndim == 2 and scores.shape[1] == 4 and len(scores) and np.isin(scores, (0, 100)).all(),
        "Expected binary M, C, A, P for each CRG prompt",
    )
    m, c, a, p = scores.astype(float).T
    if last:
        require(np.array_equal(m, c) and np.array_equal(a, p), "Last task must reuse the endpoints")
    return np.column_stack([m - c, c - a, a - p, m - p])


def check_stage(proof, row, dev, ids):
    k, b = int(row["position"]), int(row["budget"])
    t = CRG[k - 1]
    base = STUDY + "/extra" if b <= 64000 else STUDY
    prefix = "extra-lora" if b <= 64000 else "prefix-lora"
    inf = json.loads(blob(f"{base}/evidence/{TAG}/inflora-{b}-{k:02d}.json"))
    require(
        all(proof[key] == inf[key] for key in ("tag", "budget", "k", "step", "examples", "tokens", "decoder"))
        and proof["method"] == "lora"
        and inf["method"] == "inflora"
        and (proof["tag"], proof["budget"], proof["k"], proof["model"]) == (TAG, b, k, row["mixed_model"])
        and inf["model"] == row["inflora_model"]
        and (proof["step"], proof["examples"], proof["tokens"])
        == tuple(int(row[key]) for key in ("steps", "examples", "target_tokens"))
        and [item["task"] for item in proof["scores"]] == list(CRG),
        "Mixed prefix and sequential stage disagree",
    )
    folder = f"{prefix}/{TAG}/{k:02d}"
    with ZipFile(io.BytesIO(blob(f"{base}/records/{TAG}/lora-{k:02d}.zip"))) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())), "Ambiguous archive")
        step = proof["step"]
        raw = archive.read(f"{folder}/records/{step:06d}.json")
        record = json.loads(raw)
        require(
            hashlib.sha256(raw).hexdigest() == proof["record"]
            and record["signature"] == proof["training"]
            and all(record[key] == proof[key] for key in ("step", "examples", "tokens", "model")),
            "Prefix training receipt mismatch",
        )
        aux = cell(archive, f"{folder}/eval/{step:06d}", t, dev, proof, proof["scores"][k - 1], method="lora")
    require(np.array_equal([item["cluster"] for item in aux], ids), "Changed mixed prompt clusters")
    return np.array([item["value"] for item in aux])


def source():
    folder = f"{STUDY}/report/{TAG}"
    serial = records(folder + "/serial.csv")
    controls = {(int(x["budget"]), x["task"]): x for x in records(f"{STUDY}/controls/{TAG}.csv")}
    outputs = records(folder + "/tasks.csv")
    dev = groups("crg")
    reference = load_table(REPORT / "observations.csv.gz")["fisher", TAG]
    prior = {}
    with gzip.open(REPORT / "inflora-budgets/items.csv.gz", "rt") as fp:
        for r in csv.DictReader(fp):
            if r["tag"] == TAG:
                prior.setdefault((int(r["budget"]), r["task"]), []).append(
                    [float(r[v]) for v in ("M", "A", "P")]
                )
    require(list(dev) == list(CRG), "Wrong task order")
    for b in ORDER:
        print("verifying", b, flush=True)
        selected = [r for r in serial if int(r["budget"]) == b]
        require([int(r["k"]) for r in selected] == list(range(1, 11)), "Missing stage")
        history, clusters, _ = verify(TAG, b, selected, dev)
        for k, t in enumerate(CRG, 1):
            matched = [q for q in outputs if int(q["budget"]) == b and int(q["k"]) == k and q["task"] == t]
            require(len(matched) == 1, "Duplicate or missing prefix")
            r = matched[0]
            control = controls[b, t]
            orig, ids, _ = extract(reference, t, [b // 1000])
            m = orig[:, 0, 3]
            a, p = history[k][t], history[10][t]
            require(
                np.array_equal(ids, clusters[t])
                and len(ids) == 256
                and len(set(ids)) == 256
                and control["ids"] == digest([v["id"] for v in dev[t]])
                and isclose(float(control["score"]), m.mean(), abs_tol=1e-8)
                and int(r["position"]) == k
                and int(r["rows"]) == 256
                and int(r["examples"]) == b * k // 10
                and int(r["steps"]) == b * k // 160
                and r["inflora_model"] == selected[k - 1]["model"],
                "Mismatched budget, checkpoint or prompt IDs",
            )
            if k < 10:
                base = STUDY + "/extra" if b <= 64000 else STUDY
                proof = json.loads(blob(f"{base}/evidence/{TAG}/lora-{b}-{k:02d}.json"))
                c = check_stage(proof, r, dev[t], ids)
            else:
                c = m
                require(r["mixed_model"] == control["model"], "Changed full mixed reference")
            require(
                isclose(c.mean(), float(r["mixed"]), abs_tol=1e-8)
                and isclose(a.mean(), float(r["inflora"]), abs_tol=1e-8),
                "Diagonal disagrees with published score",
            )
            if b >= 64000:
                require(np.array_equal(np.column_stack([m, a, p]), prior[b, t]), "Changed MAP correspondence")
            for j in range(256):
                yield dict(
                    budget=b,
                    position=k,
                    task=t,
                    examples=int(r["examples"]),
                    steps=int(r["steps"]),
                    target_tokens=int(r["target_tokens"]),
                    item=j,
                    cluster=int(ids[j]),
                    M=m[j],
                    C=c[j],
                    A=a[j],
                    P=p[j],
                )


def reduce_scores(data):
    require(len(data) == len(ORDER) * 10 * 256, "Expected 50 paired tasks")
    rows, summary = [], []
    for b in ORDER:
        current = []
        boot = np.zeros((DRAWS, 4))
        for i, t in enumerate(CRG, 1):
            block = [x for x in data if int(x["budget"]) == b and x["task"] == t]
            require(
                [int(x["item"]) for x in block] == list(range(256))
                and [int(x["cluster"]) for x in block] == list(range(256))
                and all(
                    int(x["examples"]) == b * i // 10
                    and int(x["steps"]) == b * i // 160
                    and int(x["position"]) == i
                    for x in block
                )
                and len({x["target_tokens"] for x in block}) == 1,
                "Unpaired prefix",
            )
            scores = np.array([[float(x[k]) for k in REFS] for x in block])
            diffs = contrasts(scores, last=i == 10)
            keys = ("budget", "position", "task", "examples", "steps", "target_tokens")
            result = {k: block[0][k] for k in keys}
            result.update(dict(zip(REFS + FIELDS, np.r_[scores.mean(0), diffs.mean(0)], strict=True)))
            reps = clustered(diffs, np.arange(256), n=DRAWS, seed=10200 + i - 1)
            for key, (lo, hi) in zip(FIELDS, np.quantile(reps, [0.025, 0.975], axis=0).T, strict=True):
                result[key + "_lo"], result[key + "_hi"] = lo, hi
            current.append(result)
            boot += reps / 10
        contributions(current, FIELDS)
        rows.extend(current)
        avg = dict(budget=b) | {f: np.mean([r[f] for r in current]) for f in REFS + FIELDS}
        for key, (lo, hi) in zip(FIELDS, np.quantile(boot, [0.025, 0.975], axis=0).T, strict=True):
            avg[key + "_lo"], avg[key + "_hi"] = lo, hi
        require(
            isclose(avg["M_P"], avg["M_C"] + avg["C_A"] + avg["A_P"], abs_tol=1e-8), "Failed gap identity"
        )
        summary.append(avg)
    return summary, rows


def render(summary, rows):
    def cells(row):
        return [f"{row[k]:.2f}" for k in REFS] + [f"{row[k]:+.2f}" for k in FIELDS]

    def interval(row, k):
        return f"{row[k]:+.2f} [{row[k + '_lo']:+.2f}, {row[k + '_hi']:+.2f}]"

    cols = ["M", "C", "A", "P", "M − C", "C − A", "A − P", "M − P"]
    link = f"https://github.com/ivowang/LoopLoRA/tree/{REVISION}/experiments/inflora_scaling"
    text = [
        "# Ouro CRG 分阶段的混合参照",
        f"[固定原始归档]({link}) · [全部均分和区间](prefix.csv) · [逐任务和剔除项](prefix-by-task.csv) · [重算](../../prefix_reference.py) · [同预算分差](README.md)",
        "[128k 和 256k 两种参照下的逐项分差图](prefix.pdf)",
        "五档预算。每档的静态 InfLoRA 均依次学完十项。种子 101，原机开发集，每项 256 道题。"
        "本表对比同一道题的四个读出。M 是混合全部十项的普通 LoRA。C 是只混合前 i 项的普通 LoRA，在第 i 项上评测。"
        "A 和 P 是静态 InfLoRA 刚学完第 i 项与学完十项的分数。按任务等权，单位为百分点。",
        "$$\nM-P=(M-C)+(C-A)+(A-P).\n$$",
        "M − C 表示全任务混合与前 i 项混合的差。C 匹配 A 当时见过的任务、各项暴露量、监督 token 和更新步数。"
        "C − A 还包括混合与顺序、适配器、优化器及标定等差异。A − P 表示后续训练带来的净丢分。"
        "对第一项，C 是只训练这一项的普通 LoRA。对最后一项，C 与 M、A 与 P 各自共用输出。",
        "不同 i 的 C 来自分别从底座训练的模型，不构成连续的训练轨迹。只要 i 小于 10，本表的当前暴露量就小于该档总预算。"
        "固定 i 且 i 小于 10 时，4k、16k、64k 共用一条混合轨迹，128k、256k 共用另一条。十项混合参照沿用原有完整混合轨迹。"
        "M − C 的变化包含任务组成、混合顺序、累计训练长度等因素，不能单独归因于任务竞争。",
        "## 同预算的四个读出",
        table(["整条预算"] + cols, [[f"{r['budget'] // 1000}k", *cells(r)] for r in summary]),
        "## 抽样区间",
        "同一任务内对四个读出使用同一组提示簇重抽，在每次抽样中对十项等权。"
        "表内为 20,000 次重抽的 95% 分位区间，条件为本次训练和顺序，未校正多重比较。逐任务区间与逐项剔除见 CSV。",
        table(
            ["整条预算", *cols[4:]],
            [[f"{r['budget'] // 1000}k", *[interval(r, k) for k in FIELDS]] for r in summary],
        ),
    ]
    for b in reversed(ORDER):
        text += [
            f"## {b // 1000}k 的各任务",
            table(
                ["任务", "C 与 A 各自的暴露量"] + cols,
                [[r["task"], r["examples"], *cells(r)] for r in rows if int(r["budget"]) == b],
            ),
        ]
    (OUT / "prefix.md").write_text("\n\n".join(text) + "\n")


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--from-archive", action="store_true")
    args = p.parse_args()
    dest = OUT / "prefix-items.csv.gz"
    if args.from_archive:
        data = list(source())
    else:
        with gzip.open(dest, "rt") as fp:
            data = list(csv.DictReader(fp))
    summary, rows = reduce_scores(data)
    if args.from_archive:
        write_csv(dest, data)
    write_csv(OUT / "prefix.csv", summary)
    write_csv(OUT / "prefix-by-task.csv", rows)
    render(summary, rows)


if __name__ == "__main__":
    main()

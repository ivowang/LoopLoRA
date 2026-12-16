"""Check endpoint repeat measurements against the original, preselected test grid."""

import argparse
from statistics import mean

from .protocol import BENCHMARKS, MODELS, ROOT, read
from .report import REPORT, percent


def verify(main, repeated, *, switch=False, previous=None):
    model, bench = repeated["model"], repeated["bench"]
    evidence = repeated["weights"]
    final = evidence["final"]
    if ((main["config"]["model"], main["config"]["order"]) !=
            (model, "order1" if bench == "trace" else "algorithmic")
            or evidence["evaluator"] != main["evaluator"] or evidence["evaluation"] != main["meta"]["evaluation"]
            or not {"initial", "fresh", "unchanged", "restored"}.issubset(final)
            or len(set(final.values())) != 1 or evidence["previous"] in final.values()):
        raise ValueError("Changed protocol or deployed tensors.")
    n = len(main["matrix"])
    if set(evidence["checkpoints"]) != {str(n-1), str(n)}:
        raise ValueError("Incorrect checkpoint pair.")
    for key, check in evidence["checkpoints"].items():
        if any(check[f] != main["checkpoints"][key][f]
               for f in ("update", "checkpoint_sha256", "factors_sha256")):
            raise ValueError("Wrong checkpoint.")
    rows = repeated["scores"]
    groups = {"original", "fresh", "unchanged"}
    if switch:
        groups.update(("first_fresh", "restored", "prior", "prior_original"))
        if (previous is None or "after_switch" not in final
                or rows.get("prior_original") != main["matrix"][str(n - 1)]
                or rows.get("first_fresh") != previous["scores"]["fresh"]
                or previous["weights"]["final"]["initial"] != final["initial"]):
            raise ValueError("Missing cross-process or checkpoint switch control.")
    if rows.keys() != groups or repeated["averages"].keys() != groups or rows["original"] != main["final"]:
        raise ValueError("Wrong original results or incomplete repeats.")
    for group, row in rows.items():
        if row.keys() != main["final"].keys() or repeated["averages"][group] != mean(d["score"] for d in row.values()):
            raise ValueError("Wrong repeated macro average.")
        for task, point in row.items():
            if (any(point[k] != main["final"][task][k] for k in ("count", "ids_sha256"))
                    or not 0 <= point["score"] <= 1
                    or (bench == "crg" and point["score"] != point["correct"] / point["count"])):
                raise ValueError("Inconsistent repeated test scores.")
    comparisons = {"original_to_fresh": ("original", "fresh"), "fresh_to_unchanged": ("fresh", "unchanged")}
    if switch:
        comparisons.update(fresh_to_restored=("fresh", "restored"), between_fresh_processes=("first_fresh", "fresh"),
                           prior_original_to_prior=("prior_original", "prior"))
    if comparisons.keys() != repeated["changes"].keys() or comparisons.keys() != repeated["totals"].keys():
        raise ValueError("Missing repeat comparisons.")
    for label, records in repeated["changes"].items():
        fields = next(iter(records.values())).keys()
        if (records.keys() != main["final"].keys()
                or repeated["totals"][label] != {f: sum(v[f] for v in records.values()) for f in fields}):
            raise ValueError("Inconsistent changed-prediction totals.")
        for task, record in records.items():
            if (record["count"] != main["final"][task]["count"]
                    or any(not 0 <= v <= record["count"] for v in record.values())):
                raise ValueError("Invalid test coverage.")
            a, b = comparisons[label]
            left, right = rows[a][task], rows[b][task]
            if ((left["predictions_sha256"] == right["predictions_sha256"]) !=
                    (record["text"] == 0 and record["finish"] == 0)):
                raise ValueError("Unexpected prediction hash match.")
            if bench == "crg" and (
                    record["wrong_to_correct"] - record["correct_to_wrong"] != right["correct"] - left["correct"]
                    or record["wrong_to_correct"] + record["correct_to_wrong"] > record["text"]):
                raise ValueError("Inconsistent correct-answer flips.")


def publish(model, bench, *, switch=False):
    from looplora.reproduce import write_if_unset

    root = ROOT / model / bench / "lora-mixed"
    folder = REPORT / "repeats"
    folder.mkdir(exist_ok=True)
    stem = f"{model}-{bench}"
    main = read(REPORT / f"{stem}.json")
    receipt = read(root / ("switch" if switch else "repeat") / "summary.json")
    previous = read(folder / f"{stem}.json") if switch else None
    verify(main, receipt, switch=switch, previous=previous)
    suffix = "-switch" if switch else ""
    write_if_unset(folder / f"{stem}{suffix}.json", receipt)


def table():
    lines = ["| 底座与基准 | 主结果 | 新引擎 | 同引擎再次生成 | 主结果与新引擎文本不同数 | 同引擎两次文本不同数 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for model in MODELS:
        for bench in BENCHMARKS:
            stem = f"{model}-{bench}"
            receipt = read(REPORT / f"repeats/{stem}.json")
            verify(read(REPORT / f"{stem}.json"), receipt)
            scores = [percent(receipt["averages"][name], bench) for name in ("original", "fresh", "unchanged")]
            totals = [receipt["totals"][name] for name in ("original_to_fresh", "fresh_to_unchanged")]
            changes = [f"{item['text']:,} / {item['count']:,}" for item in totals]
            lines.append("| " + " | ".join([model.title() + " " + bench.upper(), *scores, *changes]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", nargs=2, metavar=("MODEL", "BENCH"))
    parser.add_argument("--switch", action="store_true")
    args = parser.parse_args()
    if args.publish:
        publish(*args.publish, switch=args.switch)
    else:
        print(table())

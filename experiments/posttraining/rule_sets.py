"""Post-hoc instruction analysis. Match rule ID multisets, never prompt text."""

from collections import defaultdict
from itertools import combinations
from math import isclose
import numpy as np

from .analytics import paired
from .common import root, data_root, subset, sha, digest, load, manifest
from .formatting import table, one
from .fixed_decode import ENDS
from .records import panel_scores, read
from .report import emit


def signature(rules):
    if (
        not isinstance(rules, (list, tuple))
        or not rules
        or not all(isinstance(x, str) and x.strip() for x in rules)
    ):
        raise ValueError("Expected nonempty rule identifiers")
    return tuple(sorted(rules))


def coverage(corpus):
    bundles = {signature(q) for q in corpus}
    return {z for q in bundles for z in q}, bundles


def classify(row, known, bundles):
    key = signature(row)
    shared = len(set(row) & known)
    if not shared:
        return "none"
    if shared != len(set(row)):
        return "some"
    if key in bundles:
        return "same"
    return "recombined" if len(row) > 1 else "alone"


def masks(rows, reference):
    groups = defaultdict(list)
    inside = {item for bundle in reference[1] for length in range(2,len(bundle))
              for item in combinations(bundle,length)}
    for i, x in enumerate(rows):
        size = "one" if len(x) == 1 else "multi"
        kind = classify(x, *reference)
        for key in ("all", size, size + "_" + kind):
            groups[key].append(i)
        if len(x) == len(set(x)) == 2 and kind in {"same", "recombined"}:
            groups["pair_seen" if kind == "same" else "pair_new"].append(i)
        if kind == "recombined":
            subset_only = signature(x) in inside
            groups["proper_subset" if subset_only else "never_together"].append(i)
            if len(x) == len(set(x)) == 2:
                groups["pair_embedded" if subset_only else "pair_separate"].append(i)
    return dict(groups)


def array_data(outputs, labels, external):
    results = []
    for item, ids in zip(outputs, labels, strict=True):
        n = len(signature(ids))
        if external:
            for key, score in (("flags", "score"), ("loose_flags", "loose")):
                z = item[key]
                if len(z) != n or any(v not in (0, 1) for v in z) or all(z) != item[score]:
                    raise ValueError("Invalid checker flags")
            count = sum(item["flags"])
        else:
            count = round(n * item["fraction"])
            if (
                not 0 <= count <= n
                or not isclose(count / n, item["fraction"])
                or (count == n) != item["score"]
            ):
                raise ValueError("Invalid development fraction")
        hit = item["score"]
        truncated = item["end"] == "length"
        results.append(
            dict(
                success=hit,
                nontruncated_pass=hit and not truncated,
                truncated=truncated,
                none_pass=count == 0,
                partial=0 < count < n,
                constraints=n,
                constraints_passed=count,
            )
        )
        if external:
            results[-1]["loose"] = item["loose"]
    return {k: np.array([int(row[k]) for row in results]) for k in results[0]}


def summaries(values, indices):
    out = dict(n=len(indices), **{k: int(z[indices].sum()) for k, z in values.items()})
    if out["none_pass"] + out["success"] + out["partial"] != len(indices):
        raise ValueError("Incomplete partition")
    return out


def dev(s):
    return [x for x in subset(s) if x["domain"] == "if"]


def run():
    known = {s: coverage([r["truth"]["instruction_id"] for r in dev(s)]) for s in ("warm", "train")}
    reference = tuple(a | b for a, b in zip(*known.values(), strict=True))
    sizes, rows, effects = [], [], []
    for name in ("if", "ifeval", "ifbench"):
        external = name != "if"
        if external:
            src = data_root() / "external" / (name + ".jsonl")
            raw = load(src)
            uids = [name + "/" + str(x["key"]) for x in raw]
            labels = [x["instruction_id_list"] for x in raw]
        else:
            src = root() / "corpus" / "dev.jsonl"
            raw = dev("dev")
            uids = [x["uid"] for x in raw]
            labels = [x["truth"]["instruction_id"] for x in raw]
        ids, bundles = coverage(labels)
        for split, (keys, sets) in {**known, "union": reference}.items():
            sizes.append(
                dict(
                    suite=name,
                    reference=split,
                    n=len(raw),
                    reference_rules=len(keys),
                    reference_sets=len(sets),
                    rules=len(ids),
                    sets=len(bundles),
                    common_rules=len(keys & ids),
                    common_sets=len(sets & bundles),
                    all_known=sum(set(x) <= keys for x in labels),
                    same=sum(signature(x) in sets for x in labels),
                )
            )
        groups = masks(labels, reference)
        mode = "external" if external else "dev"
        for version, sub, public in (
            ("primary", root(), "evaluations"),
            ("fixed", root() / "fixed-reduction", "fixed-decode"),
        ):
            panels = {}
            for point in ENDS:
                folder = sub / "eval" / point / "d4" / mode / name
                items, meta = panel_scores(folder)
                record = one(table(public), point=point, depth=4, mode=mode, suite=name)
                cfg = read(folder / "generated.json")["settings"]
                if (
                    [x["uid"] for x in items] != uids
                    or cfg["labels"] != sha(src)
                    or cfg["corpus"] != digest(manifest())
                    or any(record[k] != meta[k] for k in ("draw_sha", "score_sha"))
                    or int(record["success"]) != meta["success"]
                ):
                    raise ValueError("Unmatched panel")
                panels[point] = array_data(items, labels, external)
            for group, indices in groups.items():
                key = dict(suite=name, version=version, group=group)
                for p, v in panels.items():
                    rows.append(
                        dict(
                            **key,
                            point=p,
                            **summaries(v, indices),
                            two=sum(len(labels[i]) == 2 for i in indices),
                            at_least_three=sum(len(labels[i]) >= 3 for i in indices),
                            repeated_id=sum(len(labels[i]) != len(set(labels[i])) for i in indices),
                        )
                    )
                for obj in ("sft", "rl"):
                    a, b = [panels[q + "-" + obj + "-192"] for q in ("seq", "mixed")]
                    for metric in ("success", "nontruncated_pass", "loose"):
                        if metric in a:
                            effects.append(
                                dict(
                                    **key,
                                    objective=obj,
                                    metric=metric,
                                    **paired(a[metric][indices], b[metric][indices]),
                                )
                            )
    for key, data in (("coverage", sizes), ("counts", rows), ("effects", effects)):
        print(key, len(data))
        emit("rules-" + key, data)


if __name__ == "__main__":
    run()

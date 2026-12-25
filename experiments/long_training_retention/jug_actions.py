"""How far into an observed jug plan could it still succeed at the length it actually used?"""

from argparse import ArgumentParser
from collections import deque
from functools import lru_cache
import io
import json
from pathlib import Path
from zipfile import ZipFile

from .catalog import Run, read_csv, require
from .crg_histories import OUTPUT, INNER, STATIC, _group, _zipped
from .measure import archive_location, grade, unpack, write_csv

ACTIONS = tuple(f"{op} {x}" for op in ("fill", "empty") for x in "ABC") + tuple(
    f"pour {x}->{y}" for x in "ABC" for y in "ABC" if x != y
)
STAGES = {"A": 7, "stage8": 8, "stage9": 9, "P": 10}
CATEGORIES = ("short", "first", "second", "third", "rest")


def advance(capacities, state, move):
    require(move in ACTIONS, "Illegal jug action")
    op, name = move.split()
    i = "ABC".index(name[0])
    s = list(state)
    if op == "fill":
        s[i] = capacities[i]
    elif op == "empty":
        s[i] = 0
    else:
        j = "ABC".index(name[-1])
        d = min(s[i], capacities[j] - s[j])
        s[i] -= d
        s[j] += d
    return tuple(s)


@lru_cache(None)
def distance(capacities, target, start):
    q = deque([(start, 0)])
    seen = {start}
    while q:
        state, d = q.popleft()
        if target in state:
            return d
        for move in ACTIONS:
            nxt = advance(capacities, state, move)
            if nxt not in seen:
                q.append((nxt, d + 1))
                seen.add(nxt)
    raise ValueError("Unreachable target")


def first_failure(spec, actions):
    """0 means already too short. Positive j marks first infeasible prefix. -1 is a correct final state."""
    caps = tuple(spec["jug_capacities"])
    target = spec["target"]
    state = (0, 0, 0)
    require(distance(caps, target, state) == spec["min_moves"], "Incorrect minimum length")
    if len(actions) < spec["min_moves"]:
        return 0
    for j, move in enumerate(actions, 1):
        state = advance(caps, state, move)
        if distance(caps, target, state) > len(actions) - j:
            return j
    return -1


def decode(z, folder, refs, expected):
    meta = json.loads(z.read(folder + "/jugs.json"))
    meta = meta.get("metrics", meta)
    rows = unpack(meta, z.read(folder + "/jugs.jsonl.gz"))
    scores = grade("jugs", refs, rows, meta["score"])
    require(
        len(expected) == len(rows)
        and all(
            g["valid"] == 1 and g["length"] == 0 and g["value"] == float(value)
            for g, value in zip(scores, expected, strict=True)
        ),
        "Score, format or termination changed",
    )
    results = []
    for r, g, ref in zip(rows, scores, refs, strict=True):
        moves = json.loads(r["prediction"])
        pos = first_failure(ref["metadata"]["puzzle"], moves)
        require((pos == -1) == bool(g["value"]), "Solver and native scorer disagree")
        same = moves == json.loads(ref["target"])
        require(not same or pos == -1, "A reference list did not solve its puzzle")
        results.append((len(moves), pos, int(same)))
    return results


def archive():
    from .paired_history import STUDY, blob, groups, records

    refs = groups("crg")["jugs"]
    b = 256000
    paired = _group(_zipped(OUTPUT.parent / "inflora-budgets/items.csv.gz"))
    middle = _group(_zipped(INNER), True)
    for tag in STATIC:
        records_by_stage = {
            int(r["k"]): r for r in records(f"{STUDY}/report/{tag}/serial.csv") if int(r["budget"]) == b
        }
        prior = paired[tag, b, 7, 0]
        expected = {s: [r[s] for r in prior] for s in ("A", "P", "M")}
        for s in ("stage8", "stage9"):
            expected[s] = [r["score"] for r in middle[tag, b, 7, STAGES[s]]]
        require(
            len(refs) == len(prior) == 256
            and all(int(r["item"]) == j and r["task"] == "jugs" for j, r in enumerate(prior)),
            "Prompt order changed",
        )
        plans = {}
        path, folder = archive_location(
            Path("."), Run("fisher", tag, b), int(records_by_stage[10]["steps"]), True
        )
        with ZipFile(io.BytesIO(blob(str(path)))) as z:
            plans["M"] = decode(z, folder, refs, expected["M"])
        with ZipFile(io.BytesIO(blob(f"{STUDY}/records/{tag}/inflora-{b}.zip"))) as z:
            for label, k in STAGES.items():
                loc = f"inflora/{tag}/{b}/eval/{int(records_by_stage[k]['steps']):06d}/primary"
                plans[label] = decode(z, loc, refs, expected[label])
        for i, ref in enumerate(refs):
            row = dict(tag=tag, budget=b, item=i, min_moves=ref["metadata"]["puzzle"]["min_moves"])
            for label, answers in plans.items():
                row[f"{label}_length"], row[label], row[f"{label}_matches"] = answers[i]
            yield row


def summaries(rows):
    require(len(rows) == 512, "Incomplete two-model jug panel")
    out = []
    for tag in STATIC:
        group = [r for r in rows if r["tag"] == tag]
        require([int(r["item"]) for r in group] == list(range(256)), "Unexpected jug IDs")
        for r in group:
            d = int(r["min_moves"])
            require(int(r["budget"]) == 256000 and 3 <= d <= 6, "Wrong distance or exposure")
            for label in ("M", *STAGES):
                n, k = int(r[label + "_length"]), int(r[label])
                require(n >= 0 and -1 <= k <= n and (k == 0) == (n < d), "Invalid failure position or length")
                same = int(r[label + "_matches"])
                require(same in (0, 1) and (not same or k == -1), "Invalid reference match")
        for level in ("all", 3, 4, 5, 6):
            part = [r for r in group if level == "all" or int(r["min_moves"]) == level]
            for left, right in [("M", k) for k in STAGES] + [("A", "P")]:
                result = dict(tag=tag, budget=256000, min_moves=level, left=left, right=right, n=len(part))
                margin = [0] * 5
                for x, y, sign, name in ((left, right, 1, "left"), (right, left, -1, "right")):
                    result[name + "_correct"] = sum(int(r[x]) == -1 for r in part)
                    result[name + "_matches"] = sum(int(r[x + "_matches"]) for r in part)
                    losses = [int(r[y]) for r in part if int(r[x]) == -1 and int(r[y]) != -1]
                    result[name + "_wins"] = len(losses)
                    for j, f in enumerate(CATEGORIES):
                        result[name + "_" + f] = sum(min(v, 4) == j for v in losses)
                        margin[j] += sign * result[name + "_" + f]
                result["gap"] = result["left_wins"] - result["right_wins"]
                require(
                    sum(margin) == result["gap"] == result["left_correct"] - result["right_correct"],
                    "Net gap changed",
                )
                out.append(result | dict(zip(CATEGORIES, margin, strict=True)))
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--from-archive", action="store_true")
    path = OUTPUT / "jugs-items.csv"
    if parser.parse_args().from_archive:
        write_csv(path, list(archive()))
    write_csv(OUTPUT / "jugs-actions.csv", summaries(read_csv(path)))


if __name__ == "__main__":
    main()

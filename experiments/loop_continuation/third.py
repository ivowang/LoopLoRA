"""Third-round readout at confirmed factual deviations. Never used to forecast or select anchors."""
import argparse
from collections import defaultdict
import csv
import math

import numpy as np

from . import evidence, factorial, generate, measure
from .evidence import check

FIELDS = ("correct", "same", "different", "tie")
SOURCE = "third-readout.csv"


def classify(gap, tied, same):
    """A tie among wrong words also counts as ambiguous, even when the target is lower."""
    check(math.isfinite(gap) and (gap != 0 or tied) and not (tied and gap > 0), "Invalid gap")
    check(not same or (not tied and gap < 0), "Only a unique wrong top can match the factual error")
    if tied:
        return "tie"
    return "correct" if gap > 0 else ("same" if same else "different")


def count(pairs):
    """Prefix and last-call restorations use masks 7 and 8 respectively. Both means each works alone."""
    out = dict(n=len(pairs), prefix=0, restored=0, both=0)
    for field in FIELDS:
        for key in ("", "prefix_", "restored_", "both_"):
            out[key + field] = 0
    for label, old_prefix, old_last in pairs:
        check(label in FIELDS and math.isfinite(old_prefix) and math.isfinite(old_last), "Invalid readout")
        out[label] += 1
        for key, valid in (("prefix", old_prefix > 0), ("restored", old_last > 0),
                           ("both", old_prefix > 0 and old_last > 0)):
            if valid:
                out[key] += 1
                out[key + "_" + label] += 1
    return out


def extract(folder=evidence.RECORDS):
    """Store only a scalar margin and two bits per existing case from the hashed raw probes."""
    rows = []
    for arm in generate.ARMS:
        panels, _ = evidence.load(arm, "dev", False, folder)
        doc = evidence.read(folder / f"{arm}-probe.json")
        for item in doc["records"]:
            ident = item["identity"]
            if ident["split"] != "dev":
                continue
            i = ident["i"]
            path = generate.root() / "probe" / arm / f"dev-{i}.npz"
            check(ident["arm"] == arm and evidence.sha(path) == item["sha"], "Wrong readout source")
            with np.load(path, allow_pickle=False) as data:
                raw = {k: data[k] for k in ("q", "pos", "target", "new_third", "new_fourth",
                                            "now_third", "now_gap", "now_tie3", "now_tie4", "emitted")}
            d = panels[i]
            offsets = np.cumsum(d["length"]) - d["length"]
            for (k, q), case in sorted(factorial.cases(d, i).items()):
                pos = case["pos"]
                idx = offsets[q] + pos
                ix = (k - i - 1, idx)
                check((raw["q"][idx], raw["pos"][idx]) == (q, pos), "Misaligned position")
                wrong = raw["emitted"][k - i, q]
                check(wrong == raw["new_fourth"][ix] and wrong != raw["target"][idx] and
                      wrong >= 0 and not raw["now_tie4"][ix] and raw["now_gap"][ix] == case["checks"][0],
                      "Not a confirmed fourth-call error")
                gap = float(raw["now_third"][ix])
                tie = bool(raw["now_tie3"][ix])
                same = not tie and raw["new_third"][ix] == wrong
                label = classify(gap, tie, same)
                check(tie or (label == "correct") == (raw["new_third"][ix] == raw["target"][idx]),
                      "Third-call margin and decoded top disagree")
                rows.append(dict(arm=arm, i=i, k=k, q=q, pos=pos, gap=gap, tie=int(tie), same=int(same)))
    measure.save(folder / SOURCE, rows)


def run(out=measure.REPORT, folder=evidence.RECORDS):
    readouts = {}
    with (folder / SOURCE).open() as fp:
        for r in csv.DictReader(fp):
            key = (r["arm"], int(r["i"]), int(r["k"]), int(r["q"]))
            check(key not in readouts and {r["tie"], r["same"]} <= {"0", "1"}, "Invalid evidence key")
            readouts[key] = (int(r["pos"]), float(r["gap"]), r["tie"] == "1", r["same"] == "1")
    result = []
    for arm in generate.ARMS:
        d, _ = evidence.load(arm, "dev", False, folder)
        meta = evidence.read(folder / f"{arm}-calls.json")
        scores = evidence.unpack(folder / f"{arm}-calls.npz", meta["file"])
        pooled = defaultdict(list)
        for i, panel in d.items():
            cases = factorial.cases(panel, i)
            picked = np.flatnonzero(panel["pick"])
            s = scores[i]
            for k, q, pos, gaps in zip(s["k"], s["q"], s["pos"], s["gap"], strict=True):
                c = cases.pop((k, q))
                p, gap, tie, same = readouts.pop((arm, i, k, q))
                check(c["pos"] == p == pos and np.array_equal(gaps[[0, 7, 8, 15]], c["checks"]),
                      "Readout and intervention disagree")
                if c["pick"]:
                    index = (panel["length"][:q].sum() + pos)
                    j = np.searchsorted(picked, index)
                    check(picked[j] == index and gap == panel["now_third"][k - i - 1, j],
                          "Mismatch with independently packed exit anchors")
                kind = "repair" if c["repair"] else ("stable" if c["stable"] else "other")
                for when in ("first", "final"):
                    if c[when]:
                        for subset in ("all", kind):
                            for task in (0, i):
                                pooled[when, subset, task].append((classify(gap, tie, same), gaps[7], gaps[8]))
            check(not cases, "Missing cases")
        for when in ("first", "final"):
            for subset in ("all", "stable", "repair", "other"):
                for i in range(10):
                    result.append(dict(arm=arm, when=when, subset=subset, i=i or None,
                                       **count(pooled[when, subset, i])))
    check(not readouts, "Unused third-round observations")
    measure.save(out / "summary" / "third.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Extract from existing on-disk native logits")
    if parser.parse_args().extract:
        extract()
    run()

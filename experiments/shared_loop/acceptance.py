"""Verify complete raw probes and preserve every alarm independently of supplemental evidence."""
import math
from functools import lru_cache

from . import probe
from .protocol import ROOT, digest, read, treatment


def raw(model, bench, arm, report, decode):
    if digest(decode) != report["decode_sha256"]:
        raise ValueError("Different generation evidence.")
    modes = {"trained", "nonzero", "zero"} if arm == "lag" else {"trained"}
    if any(set(records) != modes for records in (report["records"], report["summary"], decode["records"])):
        raise ValueError("Wrong weight conditions.")
    n = {"trace":64, "crg":80}[bench]
    width = {"ouro":48, "inkling":24}[model]
    lagged = treatment(arm).kind != "single"
    replay = decode["reload"]
    for key, size in (("original",4), ("alternate",4), ("single",1), ("replay",4)):
        group = replay[key]
        if len(group) != size or any(r[1] not in ("stop", "length") or not 0 < len(r[0]) <= probe.LENGTH
                                     for r in group):
            raise ValueError("Missing or aborted reload probe.")
    if (replay["original"] != replay["replay"] or replay["original"][0] != replay["original"][-1]
            or replay["alternate"][0] != replay["alternate"][-1]
            or (replay["original"][0] == replay["single"][0]) != replay["single_match"]):
        raise ValueError("Inconsistent checkpoint round-trip.")
    alarm, ranks, served = set(), {}, {}
    for name in modes:
        actual = decode["records"][name]
        cases = report["records"][name]
        counts = actual["calls"]
        if len(cases) != n or len(actual["ranks"]) != n or len(actual["tokens"]) != n:
            raise ValueError("Incomplete set of compared prefixes.")
        if ((lagged and (counts.get("projections") != width or counts.get("forwards",0) < probe.LENGTH
                         or counts.get("tokens",0) < n*probe.LENGTH)) or (not lagged and counts)):
            raise ValueError("Incomplete Q/V coverage.")
        for row, chosen, top in zip(cases,actual["tokens"],actual["ranks"],strict=True):
            if (row["tokens"] != chosen or any(len(v) != probe.LENGTH for v in (chosen,top,row["gaps"],row["top"]))
                    or any(len(t) != 10 or len(set(t)) != 10 for t in top+row["top"])
                    or any(not math.isfinite(g) or g < 0. for g in row["gaps"])
                    or any(t != s[0] for t,s in zip(chosen, top, strict=True))):
                raise ValueError("Missing token, invalid ranking or malformed gap.")
        stats = probe.checks(cases)
        if report["summary"][name] != stats or stats["n"] != n*probe.LENGTH:
            raise ValueError("Inconsistent recomputed gap/coverage summary.")
        if stats["outside_top10"] or stats["top1"] < .85*stats["n"]:
            raise ValueError("Unresolved top-ten or top-one failures.")
        if stats["max_gap"] > 1.:
            alarm.add("gap")
        ranks[name] = [r["top"][0] for r in cases]
        served[name] = [r[0] for r in actual["ranks"]]
    cosine = None
    if "zero" in modes:
        cosine = probe.direction_cosine(ranks, served)
        if cosine < .5:
            alarm.add("rank")
    if report["first_token_rank_cosine"] != cosine or bool(alarm) == report["passed"]:
        raise ValueError("Wrong recorded intervention cosine or raw decision.")
    if not replay["single_match"]:
        alarm.add("batch")
    return tuple(sorted(alarm))


@lru_cache(maxsize=4)
def _recompute(model, bench, proof):
    from . import layer_probe
    if digest(layer_probe.recompute(model, bench)) != proof:
        raise ValueError("Layer metrics cannot be reproduced from the tensor receipts.")


def evidence(model, bench, arm, report, decode):
    from . import gap_probe, layer_probe
    alarms = raw(model, bench, arm, report, decode)
    proofs = dict(raw=digest(report), alerts=list(alarms))
    if arm == "lag":
        proofs["layer"] = layer_probe.verify(model, bench)
        _recompute(model, bench, proofs["layer"])
    if "gap" in alarms:
        path = ROOT / "preflight" / model / bench / arm
        extra = read(path / "gap-check.json")
        if gap_probe.recompute(model, bench, arm) != extra:
            raise ValueError("The signed high-gap checks have changed.")
        proofs["gap"] = digest(extra)
    if "batch" in alarms:
        from .batch_probe import verify
        proofs["batch"] = verify(model, bench, arm)
    return proofs


def close(model, bench, arm, report, decode):
    proofs = evidence(model, bench, arm, report, decode)
    if proofs["alerts"]:
        key = f"{model}-{bench}-{arm}"
        review = read(ROOT / "preflight" / "reviews.json")[key]
        if (review["accepted"] is not True or review["proofs"] != proofs
                or not review["finding"].strip() or not review["reviewer"].strip()):
            raise ValueError(f"Missing independent review at {key}.")
        proofs["review"] = digest(review)
    return proofs


def draft(arms, settings):
    """Only emit unsigned records, including the exact input hashes to be reviewed."""
    proposals = {}
    for model, bench in settings:
        for arm in arms:
            path = ROOT / "preflight" / model / bench / arm
            proofs = evidence(model, bench, arm, read(path/"probe.json"), read(path/"decode.json"))
            if proofs["alerts"]:
                proposals[f"{model}-{bench}-{arm}"] = dict(proofs=proofs, accepted=False, finding="", reviewer="")
    return proposals


if __name__ == "__main__":
    from looplora.run import write_json
    from .validation import PROTECTED_WAVE
    from .runner import COST
    pending = ROOT / "preflight" / "reviews-draft.json"
    write_json(pending, draft(PROTECTED_WAVE, COST))
    print(pending)

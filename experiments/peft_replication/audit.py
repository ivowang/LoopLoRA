"""Independent CPU scoring from the exact text files of each completed pair."""
from collections import Counter
import gzip
import json
from statistics import fmean
import unicodedata

from experiments.ouro_crg_full_sft.common import digest, read, sha
from looplora.run import EVAL_TOKENS
from looplora.crg_scoring import score_crg_example
from looplora.scoring import TRACE_EXACT_MATCH_TASKS, score_task, task_metric
from .evidence import chain
from .protocol import GRID, HERE, budget, check, inputs, root, settings
from .variant import native_ouro


def unique_prompts(rows):
    saved = {}
    for i, r in enumerate(rows):
        key = " ".join(unicodedata.normalize("NFKC", r["prompt"]).split())
        prev = saved.setdefault(key, i)
        check(rows[prev]["target"] == r["target"], "Ambiguous normalized prompt")
    return list(saved.values())


def is_complete(tag, n):
    path = root()/"eval"/tag
    return all((path/arm/str(n)/kind/f"{t}.json").exists()
               for arm in ("mixed", f"cl{n//1000:03d}") for kind in ("primary", "replay")
               for t in settings(tag)[2])


def response_counts(predictions):
    """Count degenerate answers without changing either the text or its score."""
    first_eos = empty = whitespace = length = 0
    for p in predictions:
        text = p["prediction"]
        immediate = p["finish_reason"] == "stop" and p["generated_tokens"] == 1
        check(not immediate or not text, "EOS should decode to empty text")
        first_eos += immediate
        empty += not text
        whitespace += text.isspace()
        length += p["finish_reason"] == "length"
    return dict(first_eos=first_eos, empty=empty, whitespace_only=whitespace, length_stops=length)


def verify(tag, n, arm, rec, task, rows, *, kind):
    home = root()/"eval"/tag/arm/str(n)/kind
    info = read(home/f"{task}.json")
    output = home/f"{task}.jsonl.gz"
    cap = EVAL_TOKENS[task]
    decoder = HERE/("decode.py" if tag.startswith("ouro") else "inkling_decode.py")
    if native_ouro(tag):
        decoder = HERE/"native_decode.py"
    ids = [r["id"] for r in rows]
    source = dict(tag=tag, arm=arm, budget=n, task=task, step=rec["step"], kind=kind,
                  model=rec["model"], ids=digest(ids), cap=cap, decoder=sha(decoder))
    check(info["source"] == source and info["rows"] == len(rows) and info["sha256"] == sha(output),
          f"Unverified predictions at {home}/{task}")
    with gzip.open(output, "rt", encoding="utf-8") as f:
        predictions = [json.loads(line) for line in f]
    check([r["id"] for r in predictions] == ids, "Dev ID mismatch")
    texts = [r["prediction"] for r in predictions]
    check(all(isinstance(x, str) for x in texts) and digest(texts) == info["texts"], "Text mismatch")
    check(info["score"] == score_task(task, texts, rows), "Score mismatch")
    if kind == "primary" or native_ouro(tag):
        check(sum(size for width, size in info["batches"]) == len(rows)
              and all(0 < width <= 2048-cap and size > 0 for width, size in info["batches"]), "Eval batches")
        for r in predictions:
            length, reason = r["generated_tokens"], r["finish_reason"]
            check(reason in ("stop", "length") and 1 <= length <= cap and (reason == "stop" or length == cap),
                  "Incorrect EOS or truncation")
    if native_ouro(tag):
        from .native_generation import identity, verify_blocks
        verify_blocks(info, predictions, identity(sha(root()/"identity"/f"{tag}.json")))
    if tag == "inkling-trace":
        from .trace_decode import verify_placement
        verify_placement(home, source)
    if tag.startswith("inkling"):
        from .inkling_evidence import verify_blocks
        verify_blocks(tag, home, info, predictions)
    return predictions, texts, info


def whitespace_effect(task, texts, rows):
    """Score the predeclared TRACE whitespace sensitivity on the same responses."""
    check(task.casefold() in TRACE_EXACT_MATCH_TASKS or task == "ScienceQA", "No whitespace check")
    adjusted = [x.lstrip() if task == "ScienceQA" else x.strip() for x in texts]

    def hits(predictions):
        return [int(score_task(task, [x], [r])) for x, r in zip(predictions, rows, strict=True)]

    raw, after = hits(texts), hits(adjusted)
    counts = Counter(zip(raw, after, strict=True))
    pct = 100*score_task(task, adjusted, rows)
    check(100*fmean(after) == pct, "Adjusted accuracy mismatch")
    return raw, dict(trimmed_score_pct=pct, trimmed_correct=sum(after),
                     gained_after_trim=counts[0,1], lost_after_trim=counts[1,0])


def score(tag, n, arm, rec, task, rows):
    preds, xs, meta = verify(tag, n, arm, rec, task, rows, kind="primary")
    repeat, ys, replay = verify(tag, n, arm, rec, task, rows, kind="replay")
    check(xs == ys and meta["score"] == replay["score"], "Independent replay differs")
    if not tag.startswith("ouro") or native_ouro(tag):
        check(preds == repeat and meta["batches"] == replay["batches"], "Native token or batch drift")
    bench = settings(tag)[1]
    strict = meta["score"]
    extra = dict(format_valid=None, correct=None, unique_score_pct=None, trimmed_score_pct=None)
    correct = []
    if bench == "crg":
        pairs = [score_crg_example(task, t, r) for t, r in zip(xs, rows, strict=True)]
        extra["format_valid"] = sum(ok for ok, _ in pairs)
        correct = [int(c) for _, c in pairs]
    else:
        ix = unique_prompts(rows)
        check(len(ix) == len(rows)-(2 if task == "NumGLUE-ds" else 0), "TRACE duplicates changed")
        extra["unique_score_pct"] = 100*score_task(task, [xs[i] for i in ix], [rows[i] for i in ix])
        extra.update(leading_whitespace=sum(t[:1].isspace() for t in xs),
                     first_space=sum(t.startswith(" ") for t in xs), first_lf=sum(t.startswith("\n") for t in xs),
                     trailing_whitespace=sum(t[-1:].isspace() for t in xs),
                     trimmed_correct=None, gained_after_trim=None, lost_after_trim=None)
        if task.casefold() in TRACE_EXACT_MATCH_TASKS or task == "ScienceQA":
            correct, sensitivity = whitespace_effect(task, xs, rows)
            extra.update(sensitivity)
    if correct:
        extra["correct"] = sum(correct)
        check(fmean(correct) == strict, "Hit count mismatch")
    result = dict(tag=tag, arm=arm, examples=n, updates=rec["step"], target_tokens=rec["tokens"],
                  task=task, metric="pass@1" if bench == "crg" else task_metric(task), count=len(xs),
                  score_pct=100*strict, **extra, **response_counts(preds),
                  generated_tokens=sum(x["generated_tokens"] for x in preds), model=rec["model"],
                  predictions=meta["sha256"], replay=replay["sha256"], texts=meta["texts"])
    if tag == "ouro-trace":
        result["training_path"] = "native-sdpa" if native_ouro(tag) else "packed"
    return result, correct


def audited_pairs(tag, *, final=False):
    model, bench, tasks, depth = settings(tag)
    dev = inputs(tag, "dev")
    points = [n for n in GRID if is_complete(tag, n)]
    check(points and (not final or tuple(points) == GRID), "No verified pairs or incomplete final grid")
    mixed = chain(tag, "mixed", recovery=final, tensors=True)
    for n in points:
        arm = f"cl{n//1000:03d}"
        serial = chain(tag, arm, recovery=True, tensors=True)
        check(set(serial) == {n} and n in mixed, "Uncommitted pair")
        a, b = mixed[n], serial[n]
        if tag == "inkling-trace":
            from .trace_provenance import receipt
            for name, model in (("mixed", a["model"]), (arm, b["model"])):
                for kind in ("primary", "replay"):
                    check(receipt(name,n,kind)["model_sha256"] == model, "TRACE log from another model")
        cell = budget(tag, n)
        check(a["step"] == b["step"] == int(cell["updates_per_arm"]) and
              a["tokens"] == b["tokens"] == int(cell["target_tokens_per_arm"]) and
              sum(map(len, dev)) == int(cell["dev_per_model"]), "Budget mismatch")
        for task, rows in zip(tasks, dev, strict=True):
            ra, ca = score(tag, n, "mixed", a, task, rows)
            rb, cb = score(tag, n, arm, b, task, rows)
            paired = dict(both=None, mixed_only=None, sequential_only=None, neither=None)
            if ca or cb:
                counts = Counter(zip(ca, cb, strict=True))
                paired = dict(both=counts[1,1], mixed_only=counts[1,0], sequential_only=counts[0,1], neither=counts[0,0])
                check(sum(paired.values()) == len(rows) and paired["sequential_only"]-paired["mixed_only"] ==
                      rb["correct"]-ra["correct"], "Paired counts")
            yield ra, rb, paired

"""Check whether immediate EOS persists without folding, without rescoring or changing training."""
import argparse
import gc
import gzip
import json
from pathlib import Path

import torch
from experiments.ouro_crg_full_sft.common import digest, log, sha, write
from looplora.run import EVAL_TOKENS
from looplora.training import prompt_ids
from .audit import is_complete, verify
from .decode import output, prepare
from .evidence import chain
from .inkling import native
from .inkling_decode import PREFILL, bind, generate, groups
from .protocol import GRID, TAGS, check, inputs, root, settings


def compare(reference, folded, separate, eos):
    check(reference and folded == reference, "One-token folded run differs from full generation")
    pairs = list(zip(reference, separate, strict=True))
    return dict(questions=len(pairs), identical=sum(a == b for a, b in pairs),
                folded_first_eos=reference.count(eos), separate_first_eos=separate.count(eos),
                both_first_eos=sum(a == b == eos for a, b in pairs))


def batches(tag, n, arm, record, backend):
    """Bind to the complete primary blocks, retaining their original cap for grouping."""
    home = output(tag, arm, n, "primary")
    for task, rows in zip(settings(tag)[2], inputs(tag, "dev"), strict=True):
        preds, _, info = verify(tag, n, arm, record, task, rows, kind="primary")
        cap = EVAL_TOKENS[task]
        prompts = [prompt_ids(backend.tokenizer, r["prompt"], 2048 - cap) for r in rows]
        layout = list(groups(prompts, cap))
        reference = [None] * len(rows)
        for part, (ix, width, chunk) in enumerate(layout):
            path = home / "blocks" / task / f"{part:04}.json.gz"
            check(sha(path) == info["blocks"][part], "Changed reference")
            data = json.loads(gzip.decompress(path.read_bytes()))
            check(data["input"] == dict(source=info["source"], code=bind(tag), indices=ix,
                                        width=width, chunk=chunk, signature=digest([prompts[j] for j in ix])),
                  "Changed prompt or batch")
            for j, seq in zip(ix, data["ids"], strict=True):
                check(reference[j] is None and digest(seq) == preds[j]["token_ids_sha256"], "Changed IDs")
                reference[j] = seq[0]
        check(None not in reference, "Incomplete reference")
        yield task, (prompts, layout, reference)


def unchunked(layout):
    """Preserve pad positions and order, splitting rows instead of the prompt axis."""
    result = []
    for indices, width, chunk in layout:
        count = PREFILL // width
        check(count > 0, "Prompt exceeds prefill limit")
        for start in range(0, len(indices), count):
            result.append((indices[start:start+count], width, None))
    return result


def collect(backend, tasks, mode):
    results = {}
    for task, (prompts, layout, _) in tasks.items():
        ids = [None] * len(prompts)
        if mode == "unchunked":
            layout = unchunked(layout)
        for indices, width, chunk in layout:
            seqs = generate(backend, prompts, indices, width, chunk, 1)
            for j, seq in zip(indices, seqs, strict=True):
                check(len(seq) == 1 and ids[j] is None, "Unexpected token count")
                ids[j] = seq[0]
        check(None not in ids, "Incomplete run")
        log("first_token", task=task, mode=mode, questions=len(ids),
            immediate_eos=ids.count(backend.tokenizer.eos_token_id))
        results[task] = ids
    return results


def run_arm(tag, n, arm):
    record = chain(tag, arm, tensors=True)[n]
    backend = prepare(tag, arm, n, record, False)
    tasks = dict(batches(tag, n, arm, record, backend))
    targets = list(backend.targets())
    eos = backend.tokenizer.eos_token_id
    layers = [getattr(t.parent, t.attribute) for t in targets]
    check(len(layers) == 24 and all(l._merged_base is not None and
          len(l.parts["all"].branches) == len(record["branches"]) for l in layers), "Incomplete bank")
    with native(backend):
        folded = collect(backend, tasks, "folded")
        full = collect(backend, tasks, "unchunked")
        for layer in layers:
            layer.set_folded(False)
        check(all(l._merged_base is None and l.parts["all"]._folded is None for l in layers),
              "Adapter still folded")
        separate = collect(backend, tasks, "separate")
        # An unadapted reference uses the original, unmodified frozen Linear modules.
        if arm == "mixed":
            for t, layer in zip(targets, layers, strict=True):
                setattr(t.parent, t.attribute, layer.base)
            base = collect(backend, tasks, "base")
    rows = {t: compare(ref, folded[t], separate[t], eos) for t, (_, _, ref) in tasks.items()}
    for t, row in rows.items():
        row.update(unchunked_first_eos=full[t].count(eos),
                   unchunked_identical=sum(x == y for x, y in zip(folded[t], full[t], strict=True)),
                   unchunked_both_eos=sum(x == y == eos for x, y in zip(folded[t], full[t], strict=True)))
    totals = {k: sum(v[k] for v in rows.values()) for k in next(iter(rows.values()))}
    result = dict(model=record["model"], branches=record["branches"], tasks=rows, total=totals,
                  batches=sum(len(b) for _, b, _ in tasks.values()),
                  inputs=digest({t: [p, b] for t, (p, b, _) in tasks.items()}),
                  folded=digest(folded), separate=digest(separate), unchunked=digest(full),
                  unchunked_batches=sum(len(unchunked(b)) for _, b, _ in tasks.values()))
    if arm == "mixed":
        result["base"] = dict(ids=digest(base), first_eos=sum(x.count(eos) for x in base.values()),
                              by_task={t: x.count(eos) for t, x in base.items()})
    artifact = root()/"diagnostics"/tag/f"first_token_{n}_{arm}_ids.json"
    write(artifact, dict(ids={t: [r["id"] for r in rows]
                              for t, rows in zip(tasks, inputs(tag, "dev"), strict=True)},
                         folded=folded, separate=separate, unchunked=full,
                         base=base if arm == "mixed" else None))
    result["raw"] = dict(file=artifact.name, sha256=sha(artifact))
    log("arm_checked", arm=arm, **totals)
    return result


def run(tag, n):
    check(is_complete(tag, n), "Requires an already evaluated pair")
    pair = {}
    for arm in ("mixed", f"cl{n//1000:03d}"):
        pair[arm] = run_arm(tag, n, arm)
        gc.collect()
        torch.cuda.empty_cache()
    check(len({v["inputs"] for v in pair.values()}) == 1, "Input mismatch between arms")
    dest = root()/"diagnostics"/tag/f"first_token_{n}.json"
    write(dest, dict(tag=tag, examples=n, depth=3, eos=199999, code=sha(Path(__file__)),
                     generation=bind(tag), arms=pair))
    print(dest, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag", choices=TAGS[1:])
    cli.add_argument("--budget", type=int, required=True, choices=GRID)
    args = cli.parse_args()
    run(args.tag, args.budget)

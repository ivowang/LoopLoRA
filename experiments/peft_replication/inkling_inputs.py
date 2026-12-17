"""Analyze the actual dev batch shapes and exercise their most expensive prefills."""
from argparse import ArgumentParser
from time import monotonic
import os
import torch
from experiments.ouro_crg_full_sft.common import log, write
from looplora.run import EVAL_TOKENS
from looplora.training import prompt_ids
from .engine import Engine, initialize
from .inkling import optimized
from .inkling_decode import generate, groups
from .protocol import TAGS, inputs, root, settings, check


def shapes(tag, tokenizer):
    rows = inputs(tag, 'dev')
    report, candidates = {}, []
    for task, dev in zip(settings(tag)[2], rows, strict=True):
        cap = EVAL_TOKENS[task]
        prompts = [prompt_ids(tokenizer, row['prompt'], 2048-cap) for row in dev]
        batches = list(groups(prompts,cap))
        check(sorted(j for block, _, _ in batches for j in block) == list(range(len(dev))), "Groups")
        report[task] = dict(rows=len(dev), batches=len(batches), prefill_forwards=0,
                            unrolls_upper=(cap-1)*len(batches))
        for j, (block, width, chunk) in enumerate(batches):
            local = min(width, chunk or width)
            n = len(block)
            cost = dict(batch=n, cached=n*(width+cap), part=local*n, attention=n*local*width,
                        square=n*local*local, width=width, prefix=n*width)
            report[task]["prefill_forwards"] += (width+local-1)//local
            report[task]["unrolls_upper"] += (width+local-1)//local
            candidates.append((cost, task, j, prompts, block, width, chunk, cap))
    chosen = {}
    for metric in candidates[0][0]:
        top = max(candidates, key=lambda v: v[0][metric])
        chosen[(top[1],top[2])] = top
    return report, chosen.values()


def inspect(cpu=False):
    if cpu:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(os.environ["INKLING_SNAPSHOT"], local_files_only=True)
    else:
        backend = initialize('inkling-crg')
        tokenizer = backend.tokenizer
        e = Engine('inkling-crg', True, backend)
        e.activate()
        e.bank.finish_task()
        e.bank.set_folded(True)
        backend.model.eval()
    for tag in TAGS[1:]:
        report, chosen = shapes(tag, tokenizer)
        log("generation_plan", tag=tag, **report)
        verified = []
        for cost, task, j, prompts, block, width, chunk, cap in chosen:
            meta = dict(tag=tag, task=task, batch_index=j, chunk=chunk, cap=cap, cost=cost)
            log("stress_batch", **meta)
            if cpu:
                continue
            torch.cuda.reset_peak_memory_stats()
            tic = monotonic()
            with optimized(backend):
                outputs = generate(backend, prompts, block, width, chunk, cap)
            proof = dict(**meta, seconds=monotonic()-tic, peak=torch.cuda.max_memory_allocated(),
                         lengths=[len(x) for x in outputs])
            verified.append(proof)
            log("stress_success", task=task, n=len(block), peak_mib=round(proof["peak"]/2**20),
                seconds=round(proof["seconds"], 3))
        if not cpu:
            write(root()/'diagnostics'/tag/'prefill.json', dict(batches=report, stress=verified))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument('--cpu',action='store_true')
    args = cli.parse_args()
    inspect(args.cpu)

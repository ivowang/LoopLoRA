"""Inkling native greedy evaluation with restartable batches and two independent merges."""
import argparse
from contextlib import ExitStack
import gc
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch
import torch
from experiments.ouro_crg_full_sft.common import atomic, digest, lock, log, read, sha, write
from experiments.ouro_crg_full_sft.decode import truncate
from looplora.run import EVAL_TOKENS
from looplora.scoring import score_task
from looplora.training import prompt_ids
from .decode import output, prepare
from .evidence import chain
from .inkling import code_id, optimized
from .protocol import GRID, HERE, TAGS, check, inputs, settings

# Total cached prompt and completion positions. Chunk only within the native prefill.
CAPACITY = 28672
PREFILL = 4096
MAX_ROWS = 128


def groups(prompts, cap):
    order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]))
    start = 0
    while start < len(order):
        end = start + 1
        while (end < len(order) and end-start < MAX_ROWS and
               (end-start+1)*(len(prompts[order[end]]) + cap) <= CAPACITY):
            end += 1
        block = order[start:end]
        width = len(prompts[block[-1]])
        size = max(1, 8*(PREFILL//(8*len(block))))
        check(width > 0 and width+cap <= 2048 and (width+cap)*len(block) <= CAPACITY,
              "Evaluation capacity")
        yield block, width, size if width*len(block) > PREFILL else None
        start = end


def bind(tag):
    return dict(**code_id(tag), decode=sha(HERE/'decode.py'), inkling_decode=sha(Path(__file__)))


@torch.inference_mode()
def generate(backend, prompts, block, width, chunk, cap):
    tok = backend.tokenizer
    model = backend.model
    check(not model.training and model.config.loop_num_passes == backend.native_depth == 3
          and model.generation_config.eos_token_id == tok.eos_token_id, "Generation settings")
    padded, masks = [], []
    for j in block:
        pad = width-len(prompts[j])
        padded.append([tok.pad_token_id]*pad+prompts[j])
        masks.append([0]*pad+[1]*len(prompts[j]))
    ids, attention = (torch.tensor(v, device='cuda') for v in (padded, masks))
    with patch.object(model.generation_config, 'prefill_chunk_size', chunk):
        seq = backend.generate(ids, attention, 3, cap)
    check(seq.size(0) == len(block) and 0 < seq.size(1) <= cap, "Missing generations")
    return [truncate(tokens, tok.eos_token_id)[0] for tokens in seq.tolist()]


def save_gzip(path, payload):
    with atomic(path) as tmp:
        tmp.write_bytes(gzip.compress(payload.encode(), mtime=0))


def batch_rows(backend, rows, source, folder, binding):
    """Persist exact token IDs per batch, including the first EOS if present."""
    tok = backend.tokenizer
    cap = source["cap"]
    prompts = [prompt_ids(tok, row['prompt'], 2048-cap) for row in rows]
    items, sizes, chunks, blocks = [None]*len(rows), [], [], []
    seconds, peak = 0., 0
    for part, (indices, width, chunk) in enumerate(groups(prompts, cap)):
        batch = folder/"blocks"/source['task']/f"{part:04}.json.gz"
        proof = batch.with_suffix(".sha256")
        expected = dict(source=source, code=binding, indices=indices, width=width, chunk=chunk,
                        signature=digest([prompts[j] for j in indices]))
        if proof.is_file():
            check(sha(batch) == proof.read_text(), "Partial evaluation batch changed")
            data = json.loads(gzip.decompress(batch.read_bytes()))
            check(data['input'] == expected, "Changed generation batch")
        else:
            torch.cuda.reset_peak_memory_stats()
            tic = time.monotonic()
            ids = generate(backend, prompts, indices, width, chunk, cap)
            data = dict(input=expected, ids=ids, seconds=time.monotonic()-tic,
                        peak=torch.cuda.max_memory_allocated(), gpu=str(torch.cuda.get_device_properties(0).uuid))
            save_gzip(batch, json.dumps(data, sort_keys=True))
            with atomic(proof) as tmp:
                tmp.write_text(sha(batch))
            log("generated", task=source["task"], part=part, width=width, chunk=chunk, rows=len(indices),
                seconds=round(data["seconds"], 3), peak_mib=round(data['peak']/2**20))
        seconds += data['seconds']
        peak = max(peak, data['peak'])
        sizes.append([width, len(indices)])
        chunks.append(chunk)
        blocks.append(sha(batch))
        for j, seq in zip(indices, data["ids"], strict=True):
            answer, reason = truncate(seq, tok.eos_token_id)
            check(items[j] is None and seq == answer and 0 < len(seq) <= cap and
                  (reason == "stop" or len(seq) == cap), "Unfinished or repeated question")
            text = tok.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            items[j] = dict(id=rows[j]["id"], prediction=text, finish_reason=reason,
                            generated_tokens=len(seq), token_ids_sha256=digest(seq))
    check(all(items), "Incomplete task")
    return items, dict(batches=sizes, chunks=chunks, blocks=blocks, seconds=seconds, peak_bytes=peak)


def evaluate(tag, arm, n, rec, replay):
    kind = 'replay' if replay else 'primary'
    home = output(tag, arm, n, kind)
    tasks = settings(tag)[2]
    binding = bind(tag)
    with lock(home/'worker.lock'), ExitStack() as stack:
        backend = None
        for task, rows in zip(tasks, inputs(tag, 'dev'), strict=True):
            path = home/f'{task}.jsonl.gz'
            receipt = home/f'{task}.json'
            source = dict(tag=tag, arm=arm, budget=n, task=task, step=rec['step'], kind=kind,
                          model=rec['model'], ids=digest([r['id'] for r in rows]), cap=EVAL_TOKENS[task],
                          decoder=binding['inkling_decode'])
            if receipt.is_file():
                prior = read(receipt)
                check(prior['source'] == source and sha(path) == prior['sha256'] and prior['code'] == binding,
                      "Stale task receipt")
                continue
            if backend is None:
                log("load_evaluation", tag=tag, arm=arm, n=n, kind=kind)
                backend = prepare(tag, arm, n, rec, replay)
                stack.enter_context(optimized(backend))
            log("decoding", tag=tag, arm=arm, n=n, task=task, kind=kind)
            items, evidence = batch_rows(backend, rows, source, home, binding)
            texts = [x['prediction'] for x in items]
            score = score_task(task, texts, rows)
            if replay:
                first = output(tag, arm, n, "primary")
                proof = read(first/f"{task}.json")
                check(proof['source']['model'] == rec['model'] and proof['score'] == score and
                      proof['texts'] == digest(texts) and proof['batches'] == evidence['batches'] and
                      digest(items) == proof['rows_sha256'], f"Nonidentical replay for {task}")
            save_gzip(path, ''.join(json.dumps(x, ensure_ascii=False, sort_keys=True)+'\n' for x in items))
            write(receipt, dict(source=source, rows=len(items), score=score, texts=digest(texts), code=binding,
                                sha256=sha(path), rows_sha256=digest(items), **evidence))
            log("task", tag=tag, arm=arm, n=n, task=task, kind=kind, score=score, seconds=evidence["seconds"])


def run(tag, budgets, mode, selector):
    for n in budgets:
        for replay in {"both":(False,True), "primary":(False,), "replay":(True,)}[mode]:
            for arm in ("mixed", f"cl{n//1000:03d}"):
                if selector != 'both' and (selector == 'mixed') != (arm == 'mixed'):
                    continue
                rec = chain(tag, arm).get(n)
                check(rec, f"Missing {tag}/{arm}/{n}")
                if replay:
                    check(all((output(tag, arm, n, 'primary')/f'{t}.json').is_file() for t in settings(tag)[2]),
                          "Primary evaluation has not finished")
                evaluate(tag, arm, n, rec, replay)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument('tag', choices=TAGS[1:])
    cli.add_argument('--budget', type=int, nargs='+', choices=GRID, required=True)
    cli.add_argument('--mode', choices=['both','primary','replay'], default='both')
    cli.add_argument('--arm', choices=['both','mixed','cl'], default='both')
    args = cli.parse_args()
    run(args.tag, args.budget, args.mode, args.arm)

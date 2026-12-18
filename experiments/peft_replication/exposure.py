"""Reconstruct planned input and minibatch costs on CPU. Never load a model or score an answer."""
from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import dataclass
import os
from pathlib import Path

from experiments.ouro_crg_full_sft.common import digest
from looplora.run import EVAL_TOKENS
from looplora.training import encode_pair, microbatches, prompt_ids
from .protocol import ARMS, GRID, TAGS, budget, check, inputs, lengths, plan, root, settings
from .variant import native_ouro


@dataclass(frozen=True)
class Size:
    ids: range
    labels: int
    dropped: int


def describe(tag, tokenizer):
    _, _, tasks, _ = settings(tag)
    stored = lengths(tag)
    rows, sizes = [], []
    for split in ('train', 'dev'):
        for i, (task, items) in enumerate(zip(tasks, inputs(tag, split), strict=True)):
            train = split == 'train'
            cap = 0 if train else EVAL_TOKENS[task]
            full, kept, target, signatures, drops = [], [], [], [], []
            group = []
            for j, item in enumerate(items):
                raw = prompt_ids(tokenizer, item['prompt'], 2**31-1)
                if train:
                    ex = encode_pair(tokenizer, item, 2048)
                    labels = len(ex.target_ids)
                    check([len(ex.ids), labels] == stored[i][j] and ex.target_ids[-1] == tokenizer.eos_token_id,
                          "Training lengths or EOS differ")
                    source = ex.ids[:-labels]
                else:
                    labels = 0
                    source = prompt_ids(tokenizer, item['prompt'], 2048-cap)
                length = min(2048-cap-labels, len(raw))
                prefix = min(128, length//2)
                check(0 < len(source) == length and source == raw[:prefix]+raw[-(length-prefix):],
                      "Unexpected retained prompt")
                full.append(len(raw))
                kept.append(length)
                target.append(labels)
                signatures.append(digest([item['id'], source, ex.target_ids if train else []]))
                drops.append(len(raw)-length)
                if train:
                    group.append(Size(range(length+labels), labels, drops[-1]))
            if train:
                sizes.append(group)
            rows.append(dict(tag=tag, split=split, task=task, rows=len(items), generation_cap=cap or None,
                             prompts_truncated=sum(x>0 for x in drops), original_prompt_tokens=sum(full),
                             kept_prompt_tokens=sum(kept), removed_prompt_tokens=sum(drops),
                             max_removed=max(drops), answer_tokens_including_eos=sum(target) if train else None,
                             inputs_sha256=digest(signatures)))
    return sizes, rows


def pieces(tag, batch, *, native=False):
    if native:
        check(tag == "ouro-trace", "Native Ouro microbatches only")
        yield from microbatches(batch, 16, 8192)
    elif tag == "ouro-trace":
        # The real implementation only uses the length of ids here.
        from .ouro import PackedOuro
        yield from PackedOuro.pieces(None, batch)
    else:
        yield from microbatches(batch, 16 if tag.endswith('crg') else 8, 2080)


def cost(tag, arm, sizes, *, native=False):
    schedule = plan(tag, arm)
    batch = 4 if tag == 'ouro-trace' else 1
    cal_rows = sum(map(len, schedule.cal))
    cal_passes = sum((len(ix)+batch-1)//batch*6 for ix in schedule.cal)
    cal_labels = sum(sizes[t][j].labels for t, ix in enumerate(schedule.cal) for j in ix)
    totals = Counter()
    peak = 0
    for g, pairs in enumerate(schedule.batches, 1):
        group = [sizes[t][j] for t,j in pairs]
        totals['examples'] += len(group)
        totals['removed_prompt_tokens'] += sum(x.dropped for x in group)
        totals['prompts_truncated'] += sum(x.dropped>0 for x in group)
        totals['target_tokens'] += sum(x.labels for x in group)
        totals['prompt_tokens'] += sum(len(x.ids)-x.labels for x in group)
        subsections = list(pieces(tag, group, native=native))
        check([x for block in subsections for x in block] == group, "Reordered minibatch")
        for block in subsections:
            totals['microbatches'] += 1
            labels = sum(x.labels for x in block)
            peak = max(peak, labels)
            totals['staged_softcap'] += int(tag.startswith('inkling') and labels > 1024)
            totals['forward_positions'] += (sum(len(x.ids)-1 for x in block) if tag.startswith('ouro') and not native
                                             else max(len(x.ids) for x in block)*len(block))
        if g in schedule.outputs:
            n = schedule.outputs[g]
            u = budget(tag, n)
            check(totals['examples'] == n and g == int(u['updates_per_arm']) and
                  totals['target_tokens'] == int(u['target_tokens_per_arm']) and
                  (not cal_rows or cal_rows == int(u['cl_calibration_rows'])), "Budget mismatch")
            yield dict(tag=tag, arm=arm, updates=g, **totals, largest_microbatch_target_tokens=peak,
                       calibration_rows=cal_rows, calibration_targets_once=cal_labels,
                       calibration_forward_backward_pairs=cal_passes)


def paired_costs(tag, sizes, *, native=False):
    full = [r for arm in ARMS for r in cost(tag, arm, sizes, native=native)]
    a, b = full[:len(GRID)], full[len(GRID):]
    for x, y, n in zip(a,b,GRID, strict=True):
        check(x["examples"] == y["examples"] == n and
              all(x[k] == y[k] for k in ("updates", "prompts_truncated", "removed_prompt_tokens",
                                         "target_tokens", "prompt_tokens")), "Unmatched exposures")
    return [r for pair in zip(a,b, strict=True) for r in pair]


def save(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    from transformers import AutoTokenizer
    cli = ArgumentParser()
    cli.add_argument("tag", choices=TAGS)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    tag = args.tag
    where = args.out or root()/'diagnostics'/tag
    ouro = tag == 'ouro-trace'
    local = os.environ['LOOPLORA_OURO_SNAPSHOT' if ouro else 'INKLING_SNAPSHOT']
    tok = AutoTokenizer.from_pretrained(local, local_files_only=True, trust_remote_code=ouro)
    sizes, rows = describe(tag, tok)
    values = paired_costs(tag, sizes, native=native_ouro(tag))
    save(where/'inputs.csv', rows)
    save(where/'cost.csv', values)
    print(tag, 'train/dev truncated', [sum(r['prompts_truncated'] for r in rows if r['split']==s)
                                       for s in ('train','dev')])
    for k in ('microbatches','calibration_forward_backward_pairs', 'staged_softcap'):
        print(k, sum(r[k] for r in values if r['arm']!='mixed' or r['examples']==GRID[-1]))

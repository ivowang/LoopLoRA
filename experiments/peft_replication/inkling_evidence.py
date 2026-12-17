"""Reassemble the raw Inkling outputs and check the exact cached batches off GPU."""
from functools import lru_cache
import gzip
import os
import json
from transformers import AutoTokenizer
from experiments.ouro_crg_full_sft.common import digest, sha
from experiments.ouro_crg_full_sft.decode import truncate
from looplora.training import prompt_ids
from .inkling_decode import bind, groups
from .protocol import check, inputs, settings


@lru_cache(maxsize=1)
def tokenizer():
    return AutoTokenizer.from_pretrained(os.environ['INKLING_SNAPSHOT'], local_files_only=True)


@lru_cache(maxsize=18)
def prompt_data(tag, task, cap):
    rows = inputs(tag, "dev")[settings(tag)[2].index(task)]
    return [prompt_ids(tokenizer(), r['prompt'], 2048-cap) for r in rows]


def verify_blocks(tag, home, meta, items):
    tok = tokenizer()
    source = meta['source']
    task, cap = source['task'], source['cap']
    prompts = prompt_data(tag, task, cap)
    binding = bind(tag)
    check(binding == meta['code'] and digest(items) == meta['rows_sha256'], "Model or text identity")
    fingerprint = []
    rows = []
    for part, (indices, width, chunk) in enumerate(groups(prompts, cap)):
        block = home/"blocks"/task/f"{part:04}.json.gz"
        checksum = sha(block)
        check(checksum == block.with_suffix('.sha256').read_text() and
              meta['chunks'][part] == chunk and meta['batches'][part] == [width, len(indices)], "Batch receipt")
        fingerprint.append(checksum)
        data = json.loads(gzip.decompress(block.read_bytes()))
        expected = dict(source=source, code=binding, indices=indices, width=width, chunk=chunk,
                        signature=digest([prompts[j] for j in indices]))
        check(data['input'] == expected and data['seconds'] >= 0 and data['peak'] > 0, "Input drift")
        for j, seq in zip(indices, data['ids'], strict=True):
            item = items[j]
            clipped, reason = truncate(seq, tok.eos_token_id)
            check(seq == clipped and 0 < len(seq) <= cap and (reason == 'stop' or len(seq) == cap) and
                  digest(seq) == item['token_ids_sha256'] and item['generated_tokens'] == len(seq) and
                  item['finish_reason'] == reason and all(isinstance(v, int) and 0 <= v < 200058 for v in seq)
                  and tok.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False) ==
                  item['prediction'], "Token-level verification failed")
            rows.append(j)
    check(sorted(rows) == list(range(len(items))) and fingerprint == meta['blocks'] and
          len(fingerprint) == len(meta['chunks']) == len(meta['batches']), "Incomplete generation blocks")

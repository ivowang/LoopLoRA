"""Check whole-benchmark train/dev separation again after tokenization and truncation."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import os
from pathlib import Path
from unicodedata import normalize

from experiments.ouro_crg_full_sft.common import digest, sha, write
from .protocol import HERE, TAGS, check, inputs, root, settings


def keep(raw, limit):
    check(limit >= 1 and raw, "Unusable prompt")
    if len(raw) <= limit:
        return raw
    head = min(128,limit//2)
    return raw[:head] + raw[head-limit:]


def assess(tag):
    from tokenizers import Tokenizer
    ouro = tag == "ouro-trace"
    folder = Path(os.environ["LOOPLORA_OURO_SNAPSHOT" if ouro else "INKLING_SNAPSHOT"])
    tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    bos, eos = ([0],0) if ouro else ([],199999)
    path = HERE/"diagnostics"/tag/"inputs.csv"
    with path.open(encoding="utf-8") as f:
        expected = {(r["split"],r["task"]):r for r in csv.DictReader(f)}
    summary = dict(tag=tag, tokenizer=sha(folder/"tokenizer.json"), inputs=sha(path))
    train = {}
    for split in ("train","dev"):
        seen = defaultdict(set)
        labels = defaultdict(set)
        count = 0
        for task, items in zip(settings(tag)[2],inputs(tag,split),strict=True):
            ref = expected[split, task]
            keys = []
            for r in items:
                raw = bos + tokenizer.encode(r["prompt"],add_special_tokens=False).ids
                answer = tokenizer.encode(r["target"],add_special_tokens=False).ids + [eos] if split=="train" else []
                visible = keep(raw or [eos], 2048-(len(answer) or int(ref["generation_cap"])))
                keys.append(digest([r["id"],visible,answer]))
                seen["id"].add(r["id"])
                seen["normalized"].add(" ".join(normalize("NFKC",r["prompt"]).split()))
                key = digest(visible)
                seen["visible"].add(key)
                labels[key].add(digest(r["target"]))
                count += 1
            check(len(items)==int(ref["rows"]) and digest(keys)==ref["inputs_sha256"],
                  f"Independent encoding changed for {split}/{task}")
        summary[split] = dict(count=count, unique={k:len(v) for k,v in seen.items()},
                              visible_with_conflicting_targets=sum(len(s)>1 for s in labels.values()))
        if split == "train":
            train = seen
        else:
            summary["overlap"] = {k:len(v & train[k]) for k,v in seen.items()}
    return summary


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    args = cli.parse_args()
    result = assess(args.tag)
    write(root()/"diagnostics"/args.tag/"separation.json",result)
    print(args.tag,result["train"],result["dev"],result["overlap"])

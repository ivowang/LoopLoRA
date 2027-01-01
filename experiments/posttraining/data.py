"""Freeze a single prompt-paired, independently checked corpus before training."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
import random
import re
import statistics
import unicodedata

from .common import digest, data_root, root, dump, sha, write
from .policy import Scheduled, DOMAINS
from .sources import files, REV
from .decode import prompt_ids


SPLITS = {"warm": 384, "train": 768, "dev": 96, "check": 32}
N = sum(SPLITS.values())
EXTERNAL = {
    "math500": "problem",
    "gsm8k": "question",
    "aime2024": "problem",
    "aime2025": "problem",
    "ifeval": "prompt",
    "ifbench": "prompt",
    "arc_challenge_dev": "question",
    "arc_challenge_test": "question",
    "mmlu_pro": "question",
    "livecodebench_v6_prompts": "question_content",
    "humanevalplus": "prompt",
    "mbppplus": "prompt",
    "supplemental/exclusion_variants": "prompt",
}


def fingerprint(content):
    s = unicodedata.normalize("NFKC", content).casefold()
    return " ".join(re.findall(r"\w+", s))


class Similarity:
    """Exact normalized match or >=50% containment of unique word 8-grams."""

    def __init__(self):
        self.exact = {}
        self.words = defaultdict(list)
        self.labels = []

    @staticmethod
    def grams(f):
        tokens = f.split()
        return {" ".join(tokens[i : i + 8]) for i in range(len(tokens) - 7)}

    def add(self, text, label):
        fp = fingerprint(text)
        self.exact[fp] = label
        grams = self.grams(fp)
        for gram in grams:
            self.words[gram].append(len(self.labels))
        self.labels.append((len(grams), label))

    def match(self, text):
        fp = fingerprint(text)
        if fp in self.exact:
            return self.exact[fp]
        grams = self.grams(fp)
        hits = Counter(i for gram in grams for i in self.words.get(gram, ()))
        for i in sorted(hits):
            count, name = self.labels[i]
            if 2 * hits[i] >= min(len(grams), count):
                return name
        return None


class CodeIndex:
    """Also exclude repeat code interfaces and identical suites of normalized cases."""

    def __init__(self, public):
        self.public = {self.key(s) for s in public}
        self.functions = set()
        self.tests = set()

    @staticmethod
    def key(name):
        return (name or "").casefold().replace("_", "")

    @classmethod
    def from_public(cls):
        names = []
        for name in ("humanevalplus", "mbppplus", "livecodebench_v6_prompts"):
            with (data_root() / "external" / (name + ".jsonl")).open() as f:
                for line in f:
                    row = json.loads(line)
                    if name == "livecodebench_v6_prompts":
                        names.extend(re.findall(r"\bdef\s+(\w+)\s*\(", row["starter_code"]))
                    else:
                        names.append(row["entry_point"])
        return cls(names)

    def match_or_add(self, truth):
        name = self.key(truth["function"])
        if name and name in self.public:
            return "public/function"
        if name and name in self.functions:
            return "pilot/function"
        outputs = truth["outputs"] if name else [s.strip() for s in truth["outputs"]]
        if len(set(map(digest, truth["inputs"]))) < 2 or len(set(map(digest, outputs))) < 2:
            return "constant_tests"
        cases = digest(
            sorted(digest(pair) for pair in zip(truth["inputs"], truth["outputs"], strict=True))
        )
        if cases in self.tests:
            return "pilot/tests"
        if name:
            self.functions.add(name)
        self.tests.add(cases)
        return None


def turns(row):
    ms = row["messages"]
    roles = [m["role"] for m in ms]
    if roles not in (["user"], ["user", "assistant"]):
        raise ValueError(roles)
    content = ms[0]["content"].strip()
    if not fingerprint(content):
        raise ValueError("empty question")
    return content


def prepared_prompt(domain, content, function=None):
    if domain == "math":
        return content + "\n\nShow your reasoning and put the final answer in \\boxed{}."
    if domain == "code":
        mode = (
            f"Implement the function `{function}`."
            if function
            else "Read from standard input and write to standard output."
        )
        return (
            content + "\n\n" + mode + " Return only the complete solution in one ```python code block."
        )
    if domain != "if":
        raise ValueError(domain)
    return content


def split_verified(rows):
    """Distribute each source × upstream difficulty stratum across all splits."""
    if len(rows) != N:
        raise ValueError("Need exactly 1280 checked prompts per domain")
    domain = rows[0]["domain"]
    rng = random.Random("pilot/101/split/" + domain)
    targets = sorted(((i + 0.5) / size, name) for name, size in SPLITS.items() for i in range(size))
    strata = sorted(rows, key=lambda r: (r["source"], r["rate"] > 0.625))
    result = {k: [] for k in SPLITS}
    for (_, split), row in zip(targets, strata, strict=True):
        result[split].append(row)
    for group in result.values():
        rng.shuffle(group)
    return result


def schedule_hashes(source):
    out = {}
    for order in ("seq", "mixed"):
        seq = [[source[domain][i]["uid"] for domain, i in batch] for batch in Scheduled(order)]
        if len(set(x for b in seq for x in b)) != 2304:
            raise ValueError("Repeated prompt id")
        out[order] = digest(seq)
    return out


def exclusions():
    index = Similarity()
    hashes = {}
    for name, key in EXTERNAL.items():
        path = data_root() / "external" / (name + ".jsonl")
        hashes[name] = sha(path)
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                index.add(row[key], "public/" + name)
    return index, hashes


def check(domain, raw, tok):
    from . import math_judge, code_judge

    if domain == "if":
        from . import instructions as judge
    else:
        judge = math_judge if domain == "math" else code_judge
    try:
        text = turns(raw)
        truth = judge.normalize(raw)
        p = prompt_ids(tok, prepared_prompt(domain, text, truth.get("function")))
    except ValueError:
        return "invalid_problem"
    if len(p) > 896:
        return "long_prompt"
    if not raw.get("outputs"):
        return "no_candidate"
    attempted = False
    for idx, answer in enumerate(raw["outputs"]):
        answer = answer.strip()
        if domain == "code":
            code = judge.extract(answer)
            answer = f"```python\n{code}\n```" if code else ""
        if not answer or any(sym in answer for sym in tok.all_special_tokens):
            continue
        ids = tok.encode(answer, add_special_tokens=False) + [2]
        if len(ids) > 1024:
            continue
        attempted = True
        if domain == "code":
            ok = judge.score(answer, truth)
        else:
            result = judge.evaluate(answer, truth)
            if result["status"] in {"checker_error", "timeout", "invalid_truth"}:
                raise RuntimeError(f"Unexpected verifier result: {result['status']}")
            ok = result["score"]
        if ok:
            return dict(
                uid=digest([domain, raw["custom_id"]]),
                domain=domain,
                source=raw["original_dataset"],
                rate=raw["passrate"],
                key=raw["custom_id"],
                prompt_hash=digest(fingerprint(text)),
                p=p,
                a=ids,
                demonstration=idx,
                truth=truth,
            )
    return "no_passing_response" if attempted else "no_in_window_response"


def make_domain(domain, tok, index):
    import pyarrow.parquet as pq

    counts = Counter()
    raw = []
    source_hashes = {}
    for path, _, _ in files(domain):
        source_hashes[path.name] = sha(path)
        raw.extend(pq.read_table(path).to_pylist())
    random.Random("pilot/101/select/" + domain).shuffle(raw)
    keep = []
    selected = set()
    code_index = CodeIndex.from_public() if domain == "code" else None
    workers = 12 if domain == "code" else 1
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(raw), 64):
            chunk = raw[i : i + 64]

            def verify(row):
                if not row.get("messages"):
                    return "empty"
                try:
                    text = turns(row)
                except ValueError:
                    return "invalid_turn"
                if index.match(text):
                    return "overlap"
                return check(domain, row, tok)

            # Math-Verify uses signal timers in the main Python thread.
            results = list(pool.map(verify, chunk)) if workers > 1 else list(map(verify, chunk))
            for row, item in zip(chunk, results, strict=True):
                if item == "overlap":
                    item = index.match(turns(row))
                elif isinstance(item, dict):
                    item = index.match(turns(row)) or item
                if isinstance(item, str):
                    counts[item] += 1
                elif item["uid"] in selected:
                    counts["repeated_id"] += 1
                elif code_index and (reason := code_index.match_or_add(item["truth"])):
                    counts[reason] += 1
                else:
                    selected.add(item["uid"])
                    index.add(turns(row), "pilot/" + domain)
                    keep.append(item)
                    if len(keep) == N:
                        break
            if len(keep) == N:
                break
            if i % 320 == 0:
                print(domain, i + len(chunk), len(keep), dict(counts), flush=True)
    if len(keep) != N:
        raise RuntimeError((domain, len(keep), counts))
    return split_verified(keep), dict(
        source_sha256=source_hashes,
        candidates=len(raw),
        selected=len(keep),
        excluded=dict(counts),
        unexamined=len(raw) - len(keep) - sum(counts.values()),
    )


def description(rows):
    return dict(
        count=len(rows),
        sources=dict(Counter(r["source"] for r in rows)),
        upstream_low=sum(r["rate"] <= 0.625 for r in rows),
        upstream_mean=statistics.mean(r["rate"] for r in rows),
        prompt_tokens=sum(len(r["p"]) for r in rows),
        response_tokens=sum(len(r["a"]) for r in rows),
        demonstration_index=dict(Counter(r["demonstration"] for r in rows)),
        order=digest([r["uid"] for r in rows]),
    )


def prepare(through="if", resume=False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"], trust_remote_code=True)
    base = root() / "corpus"
    if (base / "manifest.json").exists():
        raise FileExistsError("Existing sealed corpus")
    index, hashes = exclusions()
    report = dict(revision=REV, external_sha256=hashes, domains={}, splits={})
    data = {}
    for domain in DOMAINS:
        private = base / (domain + ".json")
        if resume and private.exists():
            record = json.loads(private.read_text())
            if record["hashes"] != hashes or record["previous"] != digest(report["domains"]):
                raise RuntimeError("Different exclusion set")
            chosen, stats = record["chosen"], record["stats"]
            for s in chosen.values():
                for row in s:
                    index.add(record["questions"][row["uid"]], "pilot/" + domain)
        else:
            chosen, stats = make_domain(domain, tok, index)
            import pyarrow.parquet as pq

            wanted = {r["key"]: r["uid"] for group in chosen.values() for r in group}
            questions = {}
            for src, _, _ in files(domain):
                for row in pq.read_table(src, columns=["messages", "custom_id"]).to_pylist():
                    if row["custom_id"] in wanted:
                        uid = wanted[row["custom_id"]]
                        text = turns(row)
                        if uid in questions and questions[uid] != text:
                            raise ValueError("Ambiguous raw ID")
                        questions[uid] = text
            write(
                private,
                dict(
                    hashes=hashes,
                    previous=digest(report["domains"]),
                    chosen=chosen,
                    stats=stats,
                    questions=questions,
                ),
            )
        data[domain] = chosen
        report["domains"][domain] = stats
        print(domain, "accepted", len(chosen["train"]), stats["excluded"], flush=True)
        if domain == through and domain != DOMAINS[-1]:
            return
    all_ids, all_questions = set(), set()
    for split in SPLITS:
        domain_groups = {d: data[d][split] for d in DOMAINS}
        rows = sum(domain_groups.values(), [])
        all_ids.update(r["uid"] for r in rows)
        all_questions.update(r["prompt_hash"] for r in rows)
        path = base / (split + ".jsonl")
        dump(path, rows)
        report["splits"][split] = dict(
            sha256=sha(path), domains={d: description(g) for d, g in domain_groups.items()}
        )
        if split == "train":
            report["schedule"] = schedule_hashes(domain_groups)
    if len(all_ids) != 3 * N or len(all_questions) != 3 * N:
        raise RuntimeError("Duplicated prompts")
    write(base / "manifest.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", default="if", choices=DOMAINS)
    parser.add_argument("--resume", action="store_true")
    prepare(**vars(parser.parse_args()))

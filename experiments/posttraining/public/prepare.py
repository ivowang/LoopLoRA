"""Check labels and source agreement, then prepare the local evaluation files."""

import collections
import hashlib
import json

from .acquire import LOCK, raw, require, valid
from .artifacts import write_rows
from .code import code_suites, live


SUITES = {
    "math500": (
        "test",
        "unique_id",
        "problem",
        "The bytes match OpenAI PRM800K's math_splits/test.jsonl Git LFS pointer.",
    ),
    "gsm8k": (
        "main/test",
        None,
        "question",
        "Every question and answer equals the OpenAI GitHub main test release. Numeric targets follow #### in answer.",
    ),
    "aime2024": (
        "train",
        "id",
        "problem",
        "Public AIME I and II transcription. HF calls the split train. Retain original IDs and three-digit answer strings. AI-MO's 2024 subset matches all answer values.",
    ),
    "aime2025": (
        "test",
        "id",
        "problem",
        "Public AIME I and II transcription. All 30 integer answers match yentinglin's public copy by numeric ID.",
    ),
    "ifeval": (
        "ifeval_input_data.jsonl (all rows)",
        "key",
        "prompt",
        "Google HF prompts retained. The Google Research GitHub prompt at key 2785 requests three placeholders. HF says one while both label files specify three.",
    ),
    "ifbench": (
        "train",
        "key",
        "prompt",
        "Test-only repository. HF calls its split train. For judging omit null values in kwargs. The rows then match the official Python package's data file.",
    ),
    "mmlu_pro": (
        "test",
        "question_id",
        "question",
        "Keep all 14 categories and variable option lengths. Letter and zero-based answer_index agree on every row.",
    ),
    "arc_challenge_dev": (
        "ARC-Challenge/validation",
        "id",
        "question",
        "Map answerKey through choices.label. Includes numeric labels and a fifth option.",
    ),
    "arc_challenge_test": (
        "ARC-Challenge/test",
        "id",
        "question",
        "Map answerKey through choices.label. Numeric labels are retained.",
    ),
}
CHECKS = {
    "math500": ["math500_pointer"],
    "gsm8k": ["gsm8k_github"],
    "aime2024": ["aime2024_compare"],
    "aime2025": ["aime2025_compare"],
    "ifeval": ["ifeval_github"],
    "ifbench": ["ifbench_package", "ifbench_github"],
}


def check_sources(ds, src, rows):
    """Check the pinned labels and return alternate public wordings for exclusion."""
    extra = []
    if ds == "gsm8k":
        require(rows == raw(src, "gsm8k_github"), "OpenAI GSM8K source mismatch")
    if ds == "math500":
        require(
            ("oid sha256:" + LOCK[ds]["sha256"]) in src["math500_pointer"].read_text(), "PRM800K mismatch"
        )
    if ds == "mmlu_pro":
        require(
            all(
                0 <= r["answer_index"] < len(r["options"]) and r["answer"] == chr(65 + r["answer_index"])
                for r in rows
            ),
            "MMLU-Pro label error",
        )
    if ds.startswith("arc_"):
        require(
            all(
                r["answerKey"] in r["choices"]["label"]
                and len(r["choices"]["text"]) == len(r["choices"]["label"])
                for r in rows
            ),
            "ARC label error",
        )
    if ds in ("ifeval", "ifbench"):
        require(
            all(len(r["kwargs"]) == len(r["instruction_id_list"]) for r in rows),
            "IF instruction length mismatch",
        )

        def clean(x):
            return dict(x, kwargs=[{k: v for k, v in d.items() if v is not None} for d in x["kwargs"]])

        if ds == "ifbench":
            require(
                [clean(r) for r in rows] == [clean(r) for r in raw(src, "ifbench_package")],
                "IFBench package mismatch",
            )
        for second, row in zip(raw(src, ds + "_github"), rows, strict=True):
            require(second["key"] == row["key"], "IF test key mismatch")
            if second["prompt"] != row["prompt"]:
                extra.append(
                    {"suite": ds, "id": row["key"], "prompt": second["prompt"], "source": ds + "_github"}
                )
    if ds.startswith("aime"):
        cmp = raw(src, ds + "_compare")
        if ds == "aime2024":
            cmp = [r for r in cmp if "2024_AIME_" in r["url"]]
        for second, row in zip(cmp, rows, strict=True):
            require(
                int(second["id"]) == int(row["id"]) and int(second["answer"]) == int(row["answer"]),
                "AIME mismatch",
            )
            if second["problem"] != row["problem"]:
                extra.append(
                    {"suite": ds, "id": row["id"], "prompt": second["problem"], "source": ds + "_compare"}
                )
    return extra


def simple(root, src):
    data = {}
    supp = {}
    extra = []
    for ds, (split, id_field, prompt, note) in SUITES.items():
        rows = raw(src, ds)
        if id_field:
            require(len({r[id_field] for r in rows}) == len(rows), "Duplicate row ID in " + ds)
        require(all(isinstance(r[prompt], str) and r[prompt].strip() for r in rows), "Empty prompt in " + ds)
        extra.extend(check_sources(ds, src, rows))
        entry = write_rows(root, ds, rows)
        entry.update(
            split=split,
            id_field=id_field,
            prompt_field=prompt,
            unique_prompts=len({r[prompt] for r in rows}),
            sources=[ds],
            checks=CHECKS.get(ds, []),
            notes=note,
            transform="Read the pinned source in file order. Preserve every native field and serialize as compact UTF-8 JSONL.",
        )
        if ds in ("ifbench", "ifeval"):
            entry["instructions"] = sum(len(r["instruction_id_list"]) for r in rows)
        if ds == "mmlu_pro":
            entry["categories"] = dict(collections.Counter(r["category"] for r in rows))
        data[ds] = entry
    extra.sort(key=lambda r: (["ifeval", "ifbench", "aime2024", "aime2025"].index(r["suite"]), int(r["id"])))
    supp["exclusion_variants"] = dict(
        write_rows(root, "supplemental/exclusion_variants", extra),
        sources=sorted({r["source"] for r in extra}),
        transform="Only variant prompt strings in public comparison files, keyed by original suite and ID. Exclusion only. Never score these as additional rows.",
    )
    return data, supp


def prompt_audit(root, data, supplemental):
    # Compare unmodified question text alone. Do not remove any source rows.
    by_text = collections.defaultdict(list)
    for name, spec in sorted(data.items()):
        path = root / spec["path"]
        if name == "livecodebench_v6":
            path = root / supplemental["livecodebench_v6_prompts"]["path"]
        with path.open("rb") as f:
            for index, line in enumerate(f):
                r = json.loads(line)
                label = r[spec["id_field"]] if spec["id_field"] else index
                by_text[r[spec["prompt_field"]]].append({"suite": name, "id": label})
    cross = [
        {"text_sha256": hashlib.sha256(key.encode()).hexdigest(), "rows": rows}
        for key, rows in by_text.items()
        if len({r["suite"] for r in rows}) > 1
    ]
    return {
        "method": "Exact primary prompt string equality in all scored suites and ARC dev, before formatting. Choices and starter code are excluded. Retain every source row.",
        "rows": sum(len(rows) for rows in by_text.values()),
        "unique_strings": len(by_text),
        "frequency_histogram": {
            str(k): v for k, v in collections.Counter(len(rows) for rows in by_text.values()).items()
        },
        "cross_suite_matches": sorted(cross, key=lambda r: r["text_sha256"]),
    }


def build(out, src):
    data, supp = simple(out, src)
    code, native = code_suites(out, src)
    data.update(code)
    supp.update(native)
    data["livecodebench_v6"], supp["livecodebench_v6_prompts"], supp["livecodebench_v6_sizes"] = live(
        out, src
    )
    return {
        "schema_version": 1,
        "sources": LOCK,
        "suites": data,
        "supplemental": supp,
        "suite_rows": sum(x["rows"] for x in data.values()),
        "prompt_audit": prompt_audit(out, data, supp),
        "source_paths_relative_to": "source root (defaults to output directory)",
        "output_paths_relative_to": "manifest.json directory",
    }


def encode_manifest(payload):
    return (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()


def records(manifest):
    for section in ("suites", "supplemental"):
        yield from manifest[section].values()


def verify_artifacts(out, manifest):
    for record in records(manifest):
        path = out / record["path"]
        require(valid(path, record), f"Output digest mismatch for {path}")
        with path.open("rb") as f:
            require(sum(1 for line in f if line.strip()) == record["rows"], f"Row count mismatch for {path}")

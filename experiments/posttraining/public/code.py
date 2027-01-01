"""Read official EvalPlus and LiveCodeBench files without executing dataset code."""

import ast
import base64
import collections
import gzip
import heapq
import json
import re
import shutil
import zlib

from ..common import atomic
from .acquire import raw, require
from .artifacts import COUNT, JSON_TYPES, file_record, write_rows


def decoded_cases(text):
    """The only permitted wrapper is one protocol-4 Unicode literal around JSON.

    Read its byte layout manually. No unpickling or dispatch of opcodes.
    """
    data = base64.b64decode(text, validate=True)
    decoder = zlib.decompressobj()
    buf = decoder.decompress(data, 256 << 20)
    require(
        decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail, "Invalid compressed stream"
    )
    require(buf[:2] == b"\x80\x04" and buf[-2:] == b"\x94.", "Unexpected envelope")
    pos = 2
    if buf[pos] == 0x95:
        require(int.from_bytes(buf[3:11], "little") == len(buf) - 11, "Invalid frame length")
        pos = 11
    require(pos < len(buf) - 2, "Invalid literal")
    size = {0x8C: 1, 0x58: 4, 0x8D: 8}.get(buf[pos])
    require(size is not None, "Expected one literal string")
    pos += 1
    n = int.from_bytes(buf[pos : pos + size], "little")
    pos += size
    require(pos + n == len(buf) - 2, "Unexpected bytes outside literal")
    return json.loads(buf[pos : pos + n].decode("utf-8"))


def lcb_row(r):
    r["private_test_cases"] = decoded_cases(r["private_test_cases"])
    for k in ("public_test_cases", "metadata"):
        r[k] = json.loads(r[k])
    require(isinstance(r["metadata"], dict), "Metadata must be a JSON object")
    for key in ("public_test_cases", "private_test_cases"):
        require(isinstance(r[key], list), "Missing cases")
        for case in r[key]:
            require(isinstance(case["input"], str) and isinstance(case["output"], str), "Non-string case")
            require(case["testtype"] in ("functional", "stdin"), "Unknown case type")
            if case["testtype"] == "functional":
                require(r["metadata"].get("func_name"), "Missing function name")
    return r


def defaults(root, ds, src):
    p = root / ("native/" + ds + ".jsonl")
    with atomic(p) as dest, gzip.open(src[ds + "_default"], "rb") as f, dest.open("wb") as out:
        shutil.copyfileobj(f, out)
    return file_record(root, p, COUNT[ds])


def paired_inputs(test, pair):
    """Compare only input values. Never evaluate the supplied test programs."""
    task = pair["task_id"]
    match = re.search(r"(?m)^ *inputs = (.*)$", test)
    require(match, "Missing input array")
    line = match.group(1)
    if task == "Mbpp/404":
        line = re.sub(r"\binf\b", "1e999", line)
    # Only literal lists, dictionaries, sets, numbers and strings are read.
    original = ast.literal_eval(line)

    def native_item(item):
        if task == "Mbpp/115":
            return [[set(t) if isinstance(t, list) and t else {} for t in item[0]]]
        if task == "Mbpp/124":
            return [float(item[0]), complex(item[1])]
        if task == "Mbpp/252":
            return [complex(item[0])]
        return item

    def key(x):
        if isinstance(x, (list, tuple)):
            return ("sequence", tuple(key(y) for y in x))
        if isinstance(x, dict):
            return ("object", frozenset((key(a), key(b)) for a, b in x.items()))
        if isinstance(x, set):
            return ("set", frozenset(key(y) for y in x))
        return (type(x).__name__, x)

    native = {key(native_item(x)) for x in pair["base_input"] + list(pair["plus_input"])}
    listed = {key(x) for x in original}
    require(listed == native, "Distinct input mismatch in " + task)
    require(len(original) == len(listed) > 0, "Missing or duplicate OriginFmt input")
    return len(listed)


def result_count(test):
    # Static syntax only. Some tasks embed a reference function instead.
    line = re.search(r"(?m)^ *results = (.*)$", test)
    if line is None:
        return None
    node = ast.parse(line.group(1), mode="eval").body
    require(isinstance(node, ast.List), "Expected a list of results")
    return len(node.elts)


def task_number(row):
    return int(str(row["task_id"]).split("/")[-1])


def code_suites(root, src):
    data, supp = {}, {}
    for ds in ("humanevalplus", "mbppplus"):
        origin = raw(src, ds + "_origin")
        default = raw(src, ds + "_default")

        by_number = {task_number(r): r for r in default}
        require(
            len(by_number) == len(default) == len(origin)
            and set(by_number) == {task_number(r) for r in origin},
            "EvalPlus ID mismatch",
        )
        totals = collections.Counter()
        dynamic = []
        for r in origin:
            pair = by_number[task_number(r)]
            require("entry_point" not in r or r["entry_point"] == pair["entry_point"], "Entry-point mismatch")
            r.update(
                entry_point=pair["entry_point"],
                atol=pair["atol"],
                base_count=len(pair["base_input"]),
                plus_count=len(pair["plus_input"]),
            )
            totals["default_base_inputs"] += r["base_count"]
            totals["default_plus_inputs"] += r["plus_count"]

            num = paired_inputs(r["test"], pair)
            outputs = result_count(r["test"])
            totals["origin_inputs"] += num
            totals["distinct_paired_inputs"] += num
            if num != r["base_count"] + r["plus_count"]:
                totals["tasks_with_different_input_counts"] += 1
            if outputs is None:
                require("ref_func(*inp)" in r["test"], "Missing reference data")
                dynamic.append(r["task_id"])
            else:
                require(num == outputs, "Input/output count mismatch")
                totals["origin_static_outputs"] += num
                totals["tasks_with_results_array"] += 1
        data[ds] = dict(
            write_rows(root, ds, origin),
            sources=[ds + "_origin", ds + "_default"],
            split="test",
            id_field="task_id",
            prompt_field="prompt",
            unique_prompts=len({r["prompt"] for r in origin}),
            counts=dict(totals),
            tasks_using_reference_function=dynamic,
            transform="Use the official OriginFmt release in order. Join default-release entry_point, atol, base_count and plus_count by the numeric suffix of task_id.",
            notes="Tests and reference programs are inert text. Default input arrays can contain repeated cases. OriginFmt and default inputs have the same distinct values after normalizing container and numeric encodings. Counts can differ due to repeated cases. Use its paired results array or its embedded reference function as indicated. No functions were run.",
        )
        supp[ds + "_native"] = dict(
            defaults(root, ds, src),
            sources=[ds + "_default"],
            schema={k: sorted({JSON_TYPES[type(r[k])] for r in default}) for k in default[0]},
            transform="Untouched default release after gzip decompression."
            + (
                " Upstream MBPP task 404 has non-finite numeric tokens and task 793 has an empty object for plus_input. Use a compatible reader."
                if ds == "mbppplus"
                else ""
            ),
        )
    return data, supp


def sorted_records(path):
    """Keep both LCB views aligned without holding every decoded case in memory."""
    offsets = []
    with path.open("rb") as f:
        while line := f.readline():
            if line.strip():
                offsets.append((json.loads(line)["question_id"], f.tell() - len(line)))
        for _, position in sorted(offsets):
            f.seek(position)
            yield json.loads(f.readline())


def live(root, src):
    sizes = []
    prompts, counts, platform, difficulty, dates = (
        [],
        collections.Counter(),
        collections.Counter(),
        collections.Counter(),
        [],
    )

    def records():
        earlier = sorted_records(src["livecodebench_jan04"])
        increment = sorted_records(src["livecodebench_v6"])
        for row in heapq.merge(earlier, increment, key=lambda r: r["question_id"]):
            r = lcb_row(row)
            prompts.append(
                {
                    k: v
                    for k, v in r.items()
                    if k not in {"public_test_cases", "private_test_cases", "metadata"}
                }
            )
            for key in ("public_test_cases", "private_test_cases"):
                counts[key] += len(r[key])
                for case in r[key]:
                    counts[case["testtype"]] += 1
            cases = r["public_test_cases"] + r["private_test_cases"]
            metrics = {"question_id": r["question_id"], "platform": r["platform"], "cases": len(cases)}
            for label in ("input", "output"):
                lengths = [len(c[label].encode("utf-8")) for c in cases]
                metrics["total_" + label + "_bytes"] = sum(lengths)
                metrics["largest_" + label + "_bytes"] = max(lengths, default=0)
            sizes.append(metrics)
            platform[r["platform"]] += 1
            difficulty[r["difficulty"]] += 1
            dates.append(r["contest_date"])
            yield r

    entry = write_rows(root, "livecodebench_v6", records())
    require(len({r["question_id"] for r in prompts}) == COUNT["livecodebench_v6"], "Duplicate LCB ID")
    require(min(dates)[:10] == "2025-01-04" and max(dates)[:10] == "2025-04-06", "LCB date mismatch")
    entry.update(
        sources=["livecodebench_jan04", "livecodebench_v6"],
        split="release_v6/test, 2025 contests",
        id_field="question_id",
        prompt_field="question_content",
        unique_prompts=len({r["question_content"] for r in prompts}),
        version="2025 contest slice of release_v6. Last seven Jan 4 LeetCode rows from test5.jsonl plus all 175 rows from test6.jsonl.",
        version_metadata={
            "builder_url": "https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/code_generation_lite.py",
            "builder_git_blob": "c71eaf4560b476b6f5c21a5732b10457ce543321",
            "builder_sha256": "973e37989fed0f069c8246776e918d0d96600d64a3730cd6242dd76bccf2f7bb",
            "builder_version": "1.0.0",
            "version_tag": "release_v6",
            "release": "release_v6",
            "configuration": "livecodebench/code_generation_lite",
            "files": {"test5.jsonl": 7, "test6.jsonl": 175},
        },
        dates_inclusive=[min(dates)[:10], max(dates)[:10]],
        platform=dict(platform),
        difficulty=dict(difficulty),
        counts=dict(counts),
        transform="Keep every row, sorted by string question_id to align with the prompts file. Parse public_test_cases and metadata as JSON. Decode private_test_cases as strict base64 and zlib then read a single length-checked UTF-8 literal and parse its JSON. No unpickling.",
        notes="Case objects contain string input, output and testtype. For functional cases, metadata.func_name names the task and each line of input is one JSON argument.",
    )
    supp = dict(
        write_rows(root, "livecodebench_v6_prompts", prompts, sort=True),
        sources=["livecodebench_jan04", "livecodebench_v6"],
        transform="Drop public and private test cases and metadata. Sort by string question_id and sort JSON keys. For exclusion only.",
    )
    sizes.sort(key=lambda x: (-x["total_input_bytes"], x["question_id"]))
    size_info = dict(
        write_rows(root, "supplemental/livecodebench_v6_sizes", sizes),
        sources=["livecodebench_jan04", "livecodebench_v6"],
        transform="All public and private cases per question, before JSON escaping. Measure UTF-8 byte counts. Sort by decreasing total input size then string question ID.",
    )
    entry["largest_case_stats"] = {
        key: max(x[key] for x in sizes) for key in sizes[0] if key.endswith("_bytes")
    }
    return entry, supp, size_info

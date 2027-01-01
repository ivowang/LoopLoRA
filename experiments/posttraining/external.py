"""Zero-shot external protocols. Keep the prompt view separate from hidden tests."""

import json
import string

from .common import data_root, load
from .data import prepared_prompt
from .decode import prompt_ids

MATH = ("math500", "gsm8k", "aime2024", "aime2025")
CODE = ("humanevalplus", "mbppplus", "livecodebench_v6")
IF = ("ifeval", "ifbench")
MC = ("arc_challenge_test", "mmlu_pro")
DEV = "arc_challenge_dev"


def datasets():
    return (*MATH, *CODE, *IF, *MC)


def arc_dev():
    test = {r["question"].strip() for r in load(data_root() / "external" / "arc_challenge_test.jsonl")}
    return [
        r for r in load(data_root() / "external" / (DEV + ".jsonl")) if r["question"].strip() not in test
    ]


def choice(raw):
    if "choices" in raw:
        texts = raw["choices"]["text"]
        index = raw["choices"]["label"].index(raw["answerKey"])
    else:
        texts = raw["options"]
        index = raw["answer_index"]
        if raw["answer"] != string.ascii_uppercase[index]:
            raise ValueError("Incorrect MMLU-Pro label")
    options = string.ascii_uppercase[: len(texts)]
    if not 0 <= index < len(texts) <= 10:
        raise ValueError("Bad options")
    items = "\n".join(f"{k}. {v}" for k, v in zip(options, texts, strict=True))
    prompt = (
        raw["question"].strip()
        + "\n\n"
        + items
        + "\n\nAnswer with only the letter of the correct option."
    )
    return prompt, options, index


def render(suite, raw, labels=True):
    if suite in MATH:
        from .math_judge import normalize

        value = str(raw["answer"]).rsplit("####", 1)[-1].strip()
        content = raw["question"] if suite == "gsm8k" else raw["problem"]
        return prepared_prompt("math", content.strip()), normalize({"ground_truth": value})
    if suite in IF:
        return raw["prompt"], raw
    if suite in CODE:
        from .code_judge import normalize

        if suite == "livecodebench_v6":
            content = raw["question_content"].strip()
            code = raw["starter_code"].strip()
            if code:
                content += "\n\nUse the following starter code.\n```python\n" + code + "\n```"
                prompt = content + "\n\nReturn only the complete solution in one ```python code block."
            else:
                prompt = prepared_prompt("code", content)
        else:
            content = raw["prompt"].strip()
            if suite == "humanevalplus":
                content = "Complete the following Python function.\n```python\n" + content + "\n```"
            prompt = prepared_prompt("code", content, raw["entry_point"])
        return prompt, normalize(raw) if labels else None
    if suite in (*MC, DEV):
        content, options, index = choice(raw)
        return content, {"options": options, "answer": index}
    raise ValueError(suite)


def raw_rows(suite, labels):
    if suite == DEV:
        yield from arc_dev()
        return
    name = suite + ("_prompts" if suite == "livecodebench_v6" and not labels else "")
    with (data_root() / "external" / (name + ".jsonl")).open() as file:
        for line in file:
            yield json.loads(line)


def examples(suite, tok, labels=False):
    domain = "math" if suite in MATH else "code" if suite in CODE else "if" if suite in IF else "general"
    for i, raw in enumerate(raw_rows(suite, labels)):
        content, truth = render(suite, raw, labels)
        key = next((raw[v] for v in ("question_id", "task_id", "id", "key", "unique_id") if v in raw), i)
        row = dict(
            domain=domain,
            suite=suite,
            uid=suite + "/" + str(key),
            p=prompt_ids(tok, content),
            truth=truth,
        )
        if domain == "general":
            options = [tok.encode(s, add_special_tokens=False) for s in truth["options"]]
            if any(len(z) != 1 for z in options):
                raise ValueError("Candidate labels must be single-token letters")
            row["allow"] = [x[0] for x in options]
        if suite == "mmlu_pro":
            row["category"] = raw["category"]
        if suite == "livecodebench_v6":
            row["category"] = "function" if raw["starter_code"].strip() else "stdin"
            row["difficulty"] = raw["difficulty"]
        yield row


def audit():
    import os
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"], trust_remote_code=True)
    for name in (DEV, *datasets()):
        rows = list(examples(name, tok))
        if len(set(r["uid"] for r in rows)) != len(rows):
            raise ValueError(f"Duplicate IDs {name}")
        print(
            name, len(rows), sum(len(r["p"]) for r in rows), max(len(r["p"]) for r in rows), flush=True
        )


if __name__ == "__main__":
    audit()

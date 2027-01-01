"""Strict Python reward for the continual post-training pilot."""

import ast
import base64
import hashlib
import json
import math
import os
import pickletools
import re
import subprocess
import tempfile
import zlib
from pathlib import Path

from ._code_worker import pack

# Pin one trusted worker for every call in this process. CPython 3.10's -I
# ignores PYTHONHASHSEED. Start with -s -S and a new environment, then remove
# the current-directory entry before importing anything else.
_WORKER = "import sys\nsys.path[:] = [p for p in sys.path if p.startswith('/usr/lib/')]\n" + Path(
    __file__
).resolve().with_name("_code_worker.py").read_text(encoding="utf8")


def _run(code: str, inputs: list, *, function=None, comparison=None, timeout=None) -> list | None:
    """Send inputs only. Distinguish sandbox setup failures from a wrong answer."""
    payload = json.dumps([code, inputs, function, comparison]).encode()
    if len(payload) > (32 if comparison == "livecodebench" else 16) * 2**20:
        return None
    with (
        tempfile.TemporaryDirectory(dir="/tmp", prefix="judge-") as jail,
        os.fdopen(os.memfd_create("judge-output"), "rb") as channel,
    ):
        command = ["/usr/bin/python3", "-s", "-S", "-B", "-X", "utf8", "-c", _WORKER, jail]
        if comparison:
            command.append(comparison)
        try:
            proc = subprocess.run(
                command,
                input=payload,
                stdout=channel,
                stderr=subprocess.DEVNULL,
                env={"PYTHONHASHSEED": "101"},
                cwd="/",
                close_fds=True,
                timeout=timeout if timeout is not None else (40 if comparison else 3),
            )
        except subprocess.TimeoutExpired:
            proc = None
        channel.seek(0)
        if channel.read(1) != b"!":
            reason = "timeout" if proc is None else f"exit status {proc.returncode}"
            raise RuntimeError(
                f"judge worker failed to enter isolation ({reason})"
            )
        if proc is None or proc.returncode != 0:
            return None
        try:
            actual = json.load(channel)
        except (ValueError, RecursionError):
            return None
        return actual if isinstance(actual, list) and len(actual) == len(inputs) else None


def extract(answer: str) -> str:
    """Pick the first Python block, an unlabelled fence or a bare program."""
    if not isinstance(answer, str) or len(answer) > 128 * 1024:
        return ""
    text = answer.rsplit("</think>", 1)[-1].strip()
    if "<think>" in text:
        return ""
    if "```" not in text:
        return text
    generic = ""
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if start is None and line.strip().startswith("```"):
            start = index + 1
            language = line.strip()[3:].lower().strip()
        elif start is not None and line.strip() == "```":
            program = "\n".join(lines[start:index]).strip()
            if language in {"python", "py", "python3"}:
                return program
            if not language and not generic:
                generic = program
            start = None
    return generic


def _literal(node):
    # Some AceCoder boundary tests use expressions such as 'A' * 200.
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        string, count = ast.literal_eval(node.left), ast.literal_eval(node.right)
        if isinstance(string, str) and isinstance(count, int) and 0 <= len(string) * count <= 65536:
            return string * count
        raise ValueError("unsupported repetition")
    return ast.literal_eval(node)


def _assertions(items):
    inputs, outputs = [], []
    function = None
    for item in items:
        if not isinstance(item, str) or len(item) > 16384:
            raise ValueError("invalid assertion")
        [statement] = ast.parse(item.strip()).body
        if not isinstance(statement, ast.Assert):
            raise ValueError("expected an assertion")
        expr = statement.test
        if not (
            isinstance(expr, ast.Compare)
            and len(expr.ops) == 1
            and isinstance(expr.ops[0], (ast.Eq, ast.Is))
            and isinstance(expr.left, ast.Call)
            and isinstance(expr.left.func, ast.Name)
        ):
            raise ValueError("unsupported assertion style")
        call = expr.left
        if function is not None and call.func.id != function:
            raise ValueError("multiple entry points")
        function = call.func.id
        args = [_literal(arg) for arg in call.args]
        kwargs = {kw.arg: _literal(kw.value) for kw in call.keywords}
        if None in kwargs or len(kwargs) != len(call.keywords):
            raise ValueError("unsupported keywords")
        expected = _literal(expr.comparators[0])
        if isinstance(expr.ops[0], ast.Is) and expected is not None and type(expected) is not bool:
            raise ValueError("unsupported identity test")
        inputs.append([pack(args, for_input=True), pack(kwargs, for_input=True)])
        outputs.append(pack(expected))
    return {"function": function, "inputs": inputs, "outputs": outputs}


def _synthetic(text):
    """Read just the flat list of text pairs. Never unpickle dataset bytes."""
    if len(text) > 2**21:
        raise ValueError("oversized encoded data")
    stream = zlib.decompressobj()
    data = stream.decompress(base64.b64decode(text, validate=True), 2**20)
    if not stream.eof or stream.unused_data:
        raise ValueError("truncated, trailing or oversized compressed data")
    # The only permitted grammar is a protocol-4 frame containing
    # [{"input": str, "output": str}, ...]. References must be to strings.
    tokens = pickletools.genops(data)
    memo = []

    def expect(*allowed):
        op, arg, pos = next(tokens)
        if op.name not in allowed:
            raise ValueError("unsupported synthetic2 record")
        return op.name, arg, pos

    def string():
        kind, value, _ = expect("SHORT_BINUNICODE", "BINUNICODE", "BINGET", "LONG_BINGET")
        if kind in ("BINGET", "LONG_BINGET"):
            value = memo[value]
            if value is None:
                raise ValueError("unexpected non-string reference")
        else:
            expect("MEMOIZE")
            memo.append(value)
        return value

    if expect("PROTO")[1] != 4 or expect("FRAME")[1] != len(data) - 11:
        raise ValueError("expected one protocol-4 frame")
    expect("EMPTY_LIST")
    expect("MEMOIZE")
    memo.append(None)
    many = expect("MARK", "EMPTY_DICT")[0] == "MARK"
    if many:
        expect("EMPTY_DICT")
    inputs, outputs = [], []
    length = 0
    while True:
        expect("MEMOIZE")
        memo.append(None)
        expect("MARK")
        if string() != "input":
            raise ValueError("missing input")
        inputs.append(string())
        if string() != "output":
            raise ValueError("missing output")
        outputs.append(string())
        length += len(inputs[-1]) + len(outputs[-1])
        if length > 2**20:
            raise ValueError("oversized expanded data")
        expect("SETITEMS")
        if not many:
            expect("APPEND")
            break
        if expect("EMPTY_DICT", "APPENDS")[0] == "APPENDS":
            break
    if expect("STOP")[2] != len(data) - 1:
        raise ValueError("trailing bytes")
    return {"inputs": inputs, "outputs": outputs}


def _livecodebench(row):
    public, private = row["public_test_cases"], row["private_test_cases"]
    if not (isinstance(public, list) and isinstance(private, list) and public and private):
        raise ValueError("both LiveCodeBench splits are required")
    cases = public + private
    kinds = {item["testtype"] for item in cases}
    if kinds == {"stdin"}:
        return {"inputs": [c["input"] for c in cases], "outputs": [c["output"] for c in cases]}
    if kinds != {"functional"}:
        raise ValueError("mixed LiveCodeBench modes")
    inputs, outputs = [], []
    for case in cases:
        args = [json.loads(line) for line in case["input"].splitlines()]
        inputs.append([pack(args, for_input=True), pack({})])
        outputs.append(pack(json.loads(case["output"])))
    return {"function": row["metadata"]["func_name"], "inputs": inputs, "outputs": outputs}


class _Infinity(ast.NodeTransformer):
    def visit_Name(self, node):
        return ast.Constant(value=math.inf) if node.id == "inf" else node


def _evalplus_values(test, field):
    # Read the OriginFmt data lines. Never import or execute the test harness.
    [line] = re.findall(rf"^ *{field} = (.*)$", test, re.MULTILINE)
    if len(line) > 2**20:
        raise ValueError("oversized EvalPlus literal")
    tree = ast.parse(line, mode="eval")
    if "inf" in line:
        # MBPP+ has three tasks with explicit +/-inf.
        tree = _Infinity().visit(tree)
    items = ast.literal_eval(tree)
    if not isinstance(items, list):
        raise ValueError("expected EvalPlus cases")
    return items


def _evalplus(row):
    task, function, test = row["task_id"], row["entry_point"], row["test"]
    cases = _evalplus_values(test, "inputs")
    if not all(isinstance(args, (list, tuple)) for args in cases):
        raise ValueError("expected positional arguments")
    inputs = [[pack(list(args), for_input=True), pack({})] for args in cases]
    method = "evalplus"
    if "ref_func(*inp)" in test:
        method = {88: "evalplus", 255: "large_digest"}.get(task, "digest")
        reference = row["code"] if "code" in row else row["prompt"] + row["canonical_solution"]
        outputs = _run(reference, inputs, function=function, comparison=method)
        if outputs is None:
            raise ValueError("EvalPlus reference failed in sandbox")
    else:
        outputs = _evalplus_values(test, "results")
        if task in {2, 7, 111, 140, 232, 249, 579, 769}:
            method = "set"
            outputs = [set(x) for x in outputs]
        elif task in {737, 787, 794}:
            method = "nonnull"
        elif task == "HumanEval/32":
            method = "root"
        outputs = [pack(x) for x in outputs]
    return {
        "function": function,
        "inputs": inputs,
        "outputs": outputs,
        "comparison": method,
        "atol": float(row.get("atol", 0)),
    }


def normalize(raw: dict) -> dict:
    """Validate an entire problem and prepare JSON-compatible cases for reuse."""
    try:
        source = raw.get("source", raw.get("original_dataset", ""))
        data = raw.get("ground_truth", raw)
        if isinstance(data, str):
            data = _synthetic(data) if source == "synthetic2" else json.loads(data)
        if isinstance(data, list):
            data = _assertions(data)
        elif "public_test_cases" in data:
            data = _livecodebench(data)
            data.update(comparison="livecodebench", atol=0)
        elif "test" in data and "entry_point" in data:
            data = _evalplus(data)
        inputs, outputs = data["inputs"], data["outputs"]
        if not (
            isinstance(inputs, list) and isinstance(outputs, list) and 0 < len(inputs) == len(outputs)
        ):
            raise ValueError("empty or misaligned test cases")
        function = data.get("function")
        if function is None:
            if not all(isinstance(v, str) for v in inputs + outputs):
                raise ValueError("expected text cases")
        elif not isinstance(function, str) or not function.isidentifier():
            raise ValueError("invalid function")
        result = {"source": source, "function": function, "inputs": inputs, "outputs": outputs}
        if "comparison" in data:
            method, atol = data["comparison"], data["atol"]
            if method not in {
                "livecodebench",
                "evalplus",
                "set",
                "nonnull",
                "root",
                "digest",
                "large_digest",
            } or not (0 <= atol <= 1e-3):
                raise ValueError("unsupported comparator")
            result.update(comparison=method, atol=atol)
        return result
    except (
        SyntaxError,
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        RecursionError,
        OverflowError,
        zlib.error,
        StopIteration,
    ) as exc:
        raise ValueError("malformed problem") from exc


def _equal(actual, expected, atol=None):
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and expected.keys() == actual.keys()
            and all(_equal(actual[k], v, atol) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_equal(a, b, atol) for a, b in zip(actual, expected))
        )
    if (
        atol is not None
        and type(actual) in (int, float)
        and type(expected) in (int, float)
        and (atol or isinstance(expected, float))
    ):
        try:
            return abs(actual - expected) <= (atol or 1e-6) + 1e-7 * abs(expected)
        except OverflowError:
            return False
    return isinstance(actual, bool) == isinstance(expected, bool) and actual == expected


def _is_root(x, coeffs, atol):
    if type(x) not in (int, float):
        return False
    try:
        residual = sum(c * math.pow(x, i) for i, c in enumerate(coeffs))
        return abs(residual) <= atol
    except (OverflowError, ValueError):
        return False


def verdict(answer: str, truth: dict) -> str:
    code = extract(answer)
    if not code:
        return "invalid_answer"
    try:
        tests = normalize(truth)
    except ValueError:
        return "invalid_truth"
    method = tests.get("comparison")
    result = _run(code, tests["inputs"], function=tests["function"], comparison=method)
    if result is None:
        return "execution_failed"
    for inp, got, expected in zip(tests["inputs"], result, tests["outputs"]):
        if method == "root":
            # The reference itself may lose precision when evaluating large
            # cancelling terms. Also accept exact agreement with its output.
            if not _equal(got, expected) and not _is_root(got, inp[0][0], tests["atol"]):
                return "wrong"
        elif tests["function"]:
            if not _equal(got, expected, tests.get("atol")):
                return "wrong"
        elif method == "livecodebench":
            if got != hashlib.sha256(expected.strip().encode()).hexdigest():
                return "wrong"
        elif not isinstance(got, str) or got.strip() != expected.strip():
            return "wrong"
    return "pass"


def score(answer: str, truth: dict) -> bool:
    """A reward of one requires every test to pass in the isolated worker."""
    return verdict(answer, truth) == "pass"

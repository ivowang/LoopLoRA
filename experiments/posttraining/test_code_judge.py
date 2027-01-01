"""Tests use hand-written programs. No generated code runs in the test process."""

import os
import signal
import sys

import pytest

from experiments.posttraining import code_judge as judge


@pytest.mark.skipif(not hasattr(os,"memfd_create"), reason="Linux memfd required")
@pytest.mark.parametrize("entered", [True, False])
def test_classify_timeout_by_isolation_marker(monkeypatch, entered):
    def hang(command, **kwargs):
        if entered:
            os.write(kwargs["stdout"].fileno(), b"!")
        raise judge.subprocess.TimeoutExpired(command, 3)
    monkeypatch.setattr(judge.subprocess, "run", hang)
    if entered:
        assert judge._run("pass", [""]) is None
    else:
        with pytest.raises(RuntimeError, match="isolation"):
            judge._run("pass", [""])

linux_root = pytest.mark.skipif(
    sys.platform != "linux" or os.geteuid() != 0,
    reason="worker requires Linux with chroot and privilege-drop capabilities",
)


@linux_root
def test_clean_worker_reads_stdio_without_parent_environment(monkeypatch):
    monkeypatch.setenv("CODE_JUDGE_MARKER", "inherited")
    code = """import os, sys
assert not os.environ
assert 'site' not in sys.modules
print(int(sys.stdin.buffer.readline()) + 1)
"""
    assert judge._run(code, ["2\n", "-3\n"]) == ["3\n", "-2\n"]


@linux_root
@pytest.mark.parametrize(
    "action",
    [
        "os.stat('.')",
        "open('/nonexistent-judge-file')",
        "import _socket; _socket.socket()",
        "os.getpid()",
    ],
)
def test_worker_kills_disallowed_syscalls_even_if_errors_caught(action):
    code = f"""import os
try:
    {action}
except BaseException:
    pass
print('unexpected')
"""
    assert judge._run(code, [""]) is None


@linux_root
def test_wall_limit_is_independent_of_worker():
    assert judge._run("while True: pass", [""], timeout=0.2) is None


@linux_root
def test_kernel_cpu_limit_terminates_worker_before_wall_timeout(monkeypatch):
    original = judge.subprocess.run
    exits = []

    def observe(*args, **kwargs):
        proc = original(*args, **kwargs)
        exits.append(proc.returncode)
        return proc

    monkeypatch.setattr(judge.subprocess, "run", observe)
    assert judge._run("while True: pass", [""], timeout=12) is None
    assert exits == [-signal.SIGKILL]


@linux_root
@pytest.mark.parametrize(
    "code",
    [
        "x = bytearray(512 * 2**20)",
        "print('x' * (5 * 2**20))",
        "import os; os._exit(0)",
        "raise RuntimeError",
        "def broken(",
    ],
)
def test_memory_output_and_runtime_failures(code):
    assert judge._run(code, [""]) is None


def ace(*assertions):
    import json

    return {"ground_truth": json.dumps(assertions), "source": "acecoder"}


@linux_root
def test_worker_command_and_payload_exclude_expected_results(monkeypatch):
    original = judge.subprocess.run
    calls = []

    def observe(command, **kwargs):
        calls.append((command, kwargs["input"], kwargs["env"]))
        return original(command, **kwargs)

    monkeypatch.setattr(judge.subprocess, "run", observe)
    assert (
        judge.verdict("def f(x): return x", ace("assert f('my input') == 'hidden result'")) == "wrong"
    )
    [(command, request, env)] = calls
    assert b"my input" in request and b"hidden result" not in request
    assert "my input" not in str(command) and "hidden result" not in str(command)
    assert env == {"PYTHONHASHSEED": "101"}


def test_extract_final_python_or_raw_program():
    extract = judge.extract
    assert extract("why\n```python\nprint(1)\n```\n</think>\n```Python3\nprint(2)\n```") == "print(2)"
    assert extract("explanation\n```py\nprint(1)\n```\ndone") == "print(1)"
    assert extract("  \nprint(1)\n") == "print(1)"
    assert extract("<think>\n```py\nprint(1)\n```") == ""
    assert extract("```python\nprint(1)") == ""
    assert extract("```javascript\nprint(1)\n```") == ""


@pytest.mark.parametrize(
    "bad",
    [
        ace(),
        ace("assert True"),
        ace("assert f(0) == 4", "assert f(1) == unknown()"),
        ace("assert f(0) == 4", "assert g(0) == 4"),
        ace("assert f(0) == 4; print(1)"),
        {"ground_truth": {"inputs": ["a"], "outputs": []}},
        {"ground_truth": {"inputs": [], "outputs": []}},
        {"ground_truth": "bogus"},
        {},
    ],
)
def test_bad_or_partial_ground_truth_never_passes(bad):
    with pytest.raises(ValueError):
        judge.normalize(bad)
    assert not judge.score("def f(x): return 4", bad)


@linux_root
def test_acecoder_real_format_an_all_tests_reward():
    truth = ace("assert greet('a'*2, end='!') == 'aa!'", "assert greet('b') == 'b.'")
    good = "def greet(name, end='.'): return name + end"
    assert judge.score(good, truth)
    assert judge.score(good, judge.normalize(truth))
    assert not judge.score("def greet(*a, **kw): return 'aa!'", truth)
    assert not judge.score("def greet(*a, **kw): raise SystemExit(0)", truth)
    assert not judge.score("", truth)


@linux_root
def test_function_outputs_preserve_python_containers_and_types():
    truth = ace("assert f((2, 1)) == ({1: {1, 2}, 2: 'x'}, [True])")
    assert judge.score("def f(arg): return ({2: 'x', 1: set(arg)}, [True])", truth)
    assert not judge.score("def f(arg): return [{1: set(arg), 2: 'x'}, [True]]", truth)
    assert not judge.score("def f(arg): return ({1: set(arg), 2: 'x'}, [1])", truth)
    assert not judge.score(
        "class Any:\n def __eq__(self, x): return True\ndef f(x): return Any()", truth
    )


@linux_root
def test_stdio_strips_outer_space_and_rejects_partial_answer():
    truth = {"ground_truth": {"inputs": ["2\n", "3\n"], "outputs": ["4", "9\n"]}}
    assert judge.score("print(int(input())**2)", truth)
    assert not judge.score("print(4)", truth)
    assert not judge.score("print(int(input())**2, 'extra')", truth)


@linux_root
def test_preserves_dictionary_and_keyword_insertion_order():
    truth = ace("assert f({'z': 1, 'a': 0}, y=1, b=2) == ['z', 'a', 'y', 'b']")
    assert judge.score("def f(d, **kw): return list(d) + list(kw)", truth)


@linux_root
@pytest.mark.parametrize(
    "expression, expected",
    [
        ("datetime.strptime('2024-02-29', '%Y-%m-%d').day", 29),
        ("urlparse('https://example.org/path').hostname", "example.org"),
    ],
)
def test_standard_library_parsers(expression, expected):
    code = f"from datetime import datetime\nfrom urllib.parse import urlparse\ndef f(): return {expression}"
    assert judge.score(code, ace(f"assert f() == {expected!r}"))


def synthetic(cases):
    import base64
    import pickle
    import zlib

    payload = zlib.compress(pickle.dumps(cases, protocol=4))
    return {"source": "synthetic2", "ground_truth": base64.b64encode(payload).decode()}


@pytest.mark.parametrize(
    "records",
    [
        [{"input": "2\n", "output": "4\n"}],
        [{"input": "2\n", "output": "4\n"}, {"input": "3\n", "output": "9\n"}],
    ],
)
def test_synthetic2_decodes_only_literal_test_records(records):
    parsed = judge.normalize(synthetic(records))
    assert parsed["inputs"] == [r["input"] for r in records]
    assert parsed["outputs"] == [r["output"] for r in records]


@pytest.mark.parametrize(
    "records",
    [
        [{"input": "1", "output": str}],
        [{"input": "1", "output": "2"}, {"input": [1], "output": [2]}],
        [{"input": "1", "output": "x" * 2**21}],
        [{"input": "1", "other": "2"}],
        [],
    ],
)
def test_synthetic2_incomplete_or_non_literal_records_rejected(records):
    with pytest.raises(ValueError):
        judge.normalize(synthetic(records))


def evalplus(test, **overrides):
    return {"test": test, "entry_point": "f", "task_id": "HumanEval/0", "atol": 0, **overrides}


@linux_root
def test_evalplus_parses_data_without_executing_harness():
    row = evalplus("""raise RuntimeError('harness must not run')
def check(candidate):
    inputs = [[2], [3]]
    results = [4.0, 9.0]
""")
    truth = judge.normalize(row)
    assert judge.score("def f(x): return x * x + 1e-7", truth)
    assert not judge.score("def f(x): return x * x + 1e-2", truth)
    assert not judge.score("def f(x): return 4", truth)


@linux_root
def test_mbppplus_container_and_infinity_semantics():
    unordered = evalplus("inputs = [[(1, 2)]]\nresults = [(2, 1)]", task_id=2)
    assert judge.score("def f(x): return x", unordered)
    assert not judge.score("def f(x): return [1]", unordered)
    nullable = evalplus("inputs = [[1], [0]]\nresults = [True, False]", task_id=737)
    assert judge.score("def f(n): return n if n else None", nullable)
    infinity = evalplus("inputs = [[-inf, inf]]\nresults = [-inf]", task_id=404)
    assert judge.score("def f(a,b): return min(a,b)", infinity)
    assert not judge.score("def f(a,b): return max(a,b)", infinity)


@linux_root
def test_evalplus_root_accepts_any_valid_root():
    row = evalplus("inputs = [[[-1, 0, 1]]]\nresults = [1.0]", task_id="HumanEval/32", atol=1e-4)
    assert judge.score("def f(coeff): return -1", row)
    assert not judge.score("def f(coeff): return 0", row)


@linux_root
def test_evalplus_generated_reference_runs_separately():
    row = evalplus(
        "inputs = [[1], [2]]\nfor inp in inputs: assertion(candidate(*inp), ref_func(*inp), 0)",
        task_id="HumanEval/15",
        prompt="def f(n):\n",
        canonical_solution="    return 'a' * (n * 2000000)",
    )
    truth = judge.normalize(row)
    assert judge.score("def f(x): return 'a' * (2000000 * x)", truth)
    assert not judge.score("def f(x): return 'b' * (2000000 * x)", truth)
    assert not judge.score("def f(x): return ref_func(x)", truth)


@linux_root
def test_lcb_both_public_and_private_stdio_cases_required():
    row = {
        "public_test_cases": [{"input": "8\n", "output": "9\n", "testtype": "stdin"}],
        "private_test_cases": [{"input": "1\n", "output": "2\n", "testtype": "stdin"}],
    }
    assert judge.score("print(int(input()) + 1)", row)
    assert not judge.score("print(9)", row)
    with pytest.raises(ValueError):
        judge.normalize({"public_test_cases": row["public_test_cases"]})


@linux_root
def test_lcb_newline_json_args_and_solution_method():
    row = {
        "metadata": {"func_name": "contains"},
        "public_test_cases": [{"input": "[1, 2]\n1", "output": "true", "testtype": "functional"}],
        "private_test_cases": [{"input": "[]\n1", "output": "false", "testtype": "functional"}],
    }
    assert judge.score("class Solution:\n def contains(self, xs, x): return x in xs", row)
    assert not judge.score("def contains(xs, x): return True", row)
    row["private_test_cases"][0]["testtype"] = "stdin"
    with pytest.raises(ValueError):
        judge.normalize(row)


@linux_root
def test_reference_root_remains_valid_after_rounding_large_coefficients():
    row = evalplus(
        "inputs = [[[1e20, -9.5e21]]]\nresults = [0.010526315789473684]",
        task_id="HumanEval/32",
        atol=1e-4,
    )
    assert judge.score("def f(coeff): return 1/95", row)
    assert not judge.score("def f(coeff): return 1/94", row)


@linux_root
def test_generated_reference_distinguishes_tuple_from_list():
    row = evalplus(
        "inputs = [[1], [2]]\nfor inp in inputs: assertion(f(*inp), ref_func(*inp), 0)",
        task_id=255,
        code="def f(n): return [(n, n)]",
    )
    truth = judge.normalize(row)
    assert judge.score("def f(x): return [(x,x)]", truth)
    assert not judge.score("def f(x): return [[x,x]]", truth)


@linux_root
def test_lcb_accepts_annotated_solution_starter_code():
    case = {"input": "[1, 3]", "output": "4", "testtype": "functional"}
    row = {
        "metadata": {"func_name": "total"},
        "public_test_cases": [case],
        "private_test_cases": [case],
    }
    code = "class Solution:\n    def total(self, xs: List[int]) -> int:\n        return sum(xs)"
    assert judge.score(code, row)


def test_direct_worker_execution_fails_before_compilation():
    from experiments.posttraining import _code_worker

    with pytest.raises(RuntimeError, match="isolation"):
        _code_worker._execute(None, [], None)


@linux_root
def test_missing_worker_is_an_infrastructure_error(monkeypatch):
    monkeypatch.setattr(judge, "_WORKER", "")
    with pytest.raises(RuntimeError, match="isolation"):
        judge.score("print(1)", {"inputs": [""], "outputs": ["1"]})


@linux_root
def test_runtime_denies_host_writes_and_process_identity(tmp_path):
    path = tmp_path / "marker.txt"
    path.write_text("unchanged")
    code = f"open({str(path)!r}, 'a').write('forbidden')"
    assert judge._run(code, [""]) is None
    assert path.read_text() == "unchanged"


@linux_root
def test_verdict_classifies_extraction_data_runtime_and_mismatch_failures():
    truth = ace("assert f() == 1")
    assert judge.verdict("```py\ndef f(): pass", truth) == "invalid_answer"
    assert judge.verdict("def f(): return 1", {}) == "invalid_truth"
    assert judge.verdict("def f(): raise ValueError", truth) == "execution_failed"
    assert judge.verdict("def f(): return 2", truth) == "wrong"
    assert judge.verdict("def f(): return 1", truth) == "pass"


@linux_root
def test_active_batch_keeps_a_single_worker_version(monkeypatch, tmp_path):
    import importlib
    import shutil
    from pathlib import Path

    snapshot = tmp_path / "judge_snapshot"
    snapshot.mkdir()
    for name in ("_code_worker.py", "code_judge.py"):
        shutil.copy(Path(judge.__file__).with_name(name), snapshot)
    monkeypatch.syspath_prepend(str(tmp_path))
    running = importlib.import_module("judge_snapshot.code_judge")
    (snapshot / "_code_worker.py").write_text("")
    assert running._run("print(11)", [""]) == ["11\n"]


@linux_root
def test_livecodebench_aggregate_output_above_channel_limit():
    case = {"input": "2500000", "output": "x" * 2500000, "testtype": "stdin"}
    row = {"public_test_cases": [case], "private_test_cases": [case]}
    assert judge.score("print('x' * int(input()))", row)
    assert not judge.score("print('x' * (int(input()) - 1))", row)


@linux_root
def test_hash_order_and_default_rng_are_repeatable_across_workers():
    code = """import sys, random
assert all(path.startswith('/usr/lib/') for path in sys.path)
print(hash('repeat'), list({'red','green','blue'}), random.random())
"""
    first = judge._run(code, [""])
    assert first and first == judge._run(code, [""])


@linux_root
def test_livecodebench_transport_limits_cover_large_official_tests():
    case = {"input": "x" * 9000000, "output": "9000000", "testtype": "stdin"}
    row = {"public_test_cases": [case], "private_test_cases": [case]}
    assert judge.score("print(len(input()))", row)


@linux_root
def test_livecodebench_transport_output_for_large_official_tests():
    case = {"input": "2400000", "output": '"' + "x" * 2400000 + '"', "testtype": "functional"}
    row = {"public_test_cases": [case], "private_test_cases": [case], "metadata": {"func_name": "f"}}
    assert judge.score("def f(n): return 'x' * n", row)

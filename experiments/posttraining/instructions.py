"""CPU-only Dolci, IFEval and IFBench grading with pinned, local upstream rules."""

import atexit
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import sys
import tempfile
import threading
from time import monotonic


_ROOTS = ("deps", "open-instruct", "google-research", "IFBench")
_DIGEST = "98181984b62a0de8b2858d029eeadeba413f56bfe0720e3a9b39c711d98e212f"
_TIMEOUT = 2.0
_LIMIT = 2 ** 20


def _load(root):
    """Once per worker. Authenticate the cache before adding it to sys.path."""
    digest = sha256()
    for name in sorted((*_ROOTS, "nltk_data")):
        for path in sorted((root / name).rglob("*")):
            rel = path.relative_to(root)
            if not path.is_file() or any(p.endswith(".dist-info") or p in ("bin", "__pycache__")
                                         for p in rel.parts):
                continue
            digest.update(f"{sha256(path.read_bytes()).hexdigest()}  {rel}\n".encode())
    if digest.hexdigest() != _DIGEST:
        raise RuntimeError("missing or modified IF source files")
    if (root / "IFBench/ifbench/.nltk_data").resolve() != root / "nltk_data":
        raise RuntimeError("missing IFBench data link")
    sys.path[:0] = [str(root / name) for name in _ROOTS]
    import nltk
    import langdetect

    nltk.data.path[:] = os.environ["NLTK_DATA"].split(os.pathsep)
    for path in ("tokenizers/punkt", "tokenizers/punkt_tab/english", "corpora/stopwords",
                 "taggers/averaged_perceptron_tagger_eng"):
        nltk.data.find(path)
    langdetect.DetectorFactory.seed = 0
    from open_instruct import ifeval_constraints
    from open_instruct.IFEvalG.instructions_registry import INSTRUCTION_DICT
    from instruction_following_eval import evaluation_lib as google
    import evaluation_lib as allenai

    return ifeval_constraints, INSTRUCTION_DICT, {"ifeval": google, "ifbench": allenai}


def _read_only(event, args):
    if event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
        raise PermissionError("IF verification is read-only")
    if event in ("socket.connect", "socket.getaddrinfo", "socket.bind", "subprocess.Popen",
                 "os.system", "os.rename", "os.remove", "os.rmdir"):
        raise PermissionError(event)
    if event == "os.mkdir":
        # IFBench calls mkdir(exist_ok=True) on its existing resource directory.
        if os.path.isdir(args[0]):
            raise FileExistsError(args[0])
        raise PermissionError(event)


def _arguments(rule, kwargs):
    for name, value in kwargs.items():
        if name in ("keywords", "forbidden_words"):
            valid = isinstance(value, list) and value and all(
                isinstance(v, str) and v.strip() for v in value)
        elif name.startswith("num_") or name.endswith("frequency") or name in (
            "N", "n", "m", "small_n", "n_sent", "n_words", "n_start", "n_end", "nth_paragraph",
        ):
            valid = type(value) is int and value >= (0 if name in ("n_start", "n_end") else 1)
        else:
            valid = isinstance(value, str) and value.strip()
        if not valid:
            raise ValueError(f"invalid argument {name}")
    # These rules pass the target directly to re.search or re.findall.
    for word in kwargs.get("keywords", []):
        re.compile(word, re.IGNORECASE)
    for word in kwargs.get("forbidden_words", []):
        re.compile(r"\b" + word + r"\b", re.IGNORECASE)
    if rule in ("keywords:frequency", "keywords:word_once",
                "keywords:word_count_different_numbers", "count:count_increment_word"):
        for key in ("keyword", "keyword1", "keyword2"):
            if key in kwargs:
                re.compile(kwargs[key].strip(), re.IGNORECASE)


def _training(label, validation, registry):
    bundle = validation.parse_constraint_bundle(label)
    issues = validation.if_training_issues(bundle)
    if issues:
        raise ValueError(", ".join(issues))
    ids = bundle["instruction_id"]
    if len(ids) > 5:
        raise ValueError("expected up to five Dolci constraints")
    kwargs = [{k: v for k, v in q.items() if v is not None} for q in bundle["kwargs"]]
    checkers = []
    before = random.getstate()
    for name, args in zip(ids, kwargs, strict=True):
        _arguments(name, args)
        checker = registry[name](name)
        checker.build_description(**args)
        if name == "new:copy_span_idx" and not (
            args["n_start"] <= args["n_end"] < len(args["prompt_to_repeat"])
        ):
            raise ValueError("invalid character span")
        checkers.append(checker)
    if before != random.getstate():
        raise ValueError("incomplete target requested a random default")
    return {"instruction_id": ids, "kwargs": kwargs}, checkers


def _benchmark(row, validation, lib):
    prompt = row["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("missing benchmark prompt")
    bundle = validation.parse_constraint_bundle({
        "instruction_id": row["instruction_id_list"], "kwargs": row["kwargs"],
    })
    ids = bundle["instruction_id"]
    if any(name not in lib.instructions_registry.INSTRUCTION_DICT for name in ids):
        raise ValueError("unknown benchmark constraint")
    # IFBench's loose path expects null padding removed by the strict path.
    kwargs = [{k: v for k, v in q.items() if v is not None} for q in bundle["kwargs"]]
    return lib.InputExample(int(row["key"]), ids, prompt, kwargs)


def _check(mode, label, answer, validation, registry, benchmarks):
    try:
        if mode in ("normalize", "train"):
            truth, checkers = _training(label, validation, registry)
            if mode == "normalize":
                return truth
        else:
            lib = benchmarks[mode]
            inp = _benchmark(label, validation, lib)
    except (ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError,
            AttributeError, AssertionError, re.error) as exc:
        return {"status": "invalid_truth", "error": str(exc)[:160]}

    if mode == "train":
        return {"flags": [bool(c.check_following(answer)) for c in checkers]}
    # Google draws a random letter on keys 1122 and 1129. Both modes must see
    # the same draw regardless of batch order or prior training checks.
    responses = {inp.prompt: answer}
    try:
        random.seed(inp.key)
        strict = lib.test_instruction_following_strict(inp, responses)
        random.seed(inp.key)
        loose = lib.test_instruction_following_loose(inp, responses)
    except RecursionError:
        # The Google checker only catches ValueError from json.loads.
        if "detectable_format:json_format" not in inp.instruction_id_list:
            raise
        return {"status": "invalid_answer"}
    except (IndexError, csv.Error):
        # IFBench indexes the first character even on an empty CSV field.
        if not any(k.startswith("custom:csv_") for k in inp.instruction_id_list):
            raise
        return {"status": "invalid_answer"}
    return {"flags": strict.follow_instruction_list, "loose_flags": loose.follow_instruction_list}


def _serve(root):
    sys.addaudithook(_read_only)
    # NLTK's inference-only tagger calls gettempdir() to name an unused save
    # location. Supplying the name avoids tempfile's write-and-delete probe.
    tempfile.tempdir = "/tmp"
    validators = _load(root)
    print("ready")
    for line in sys.stdin.buffer:
        mode, label, answer = json.loads(line)
        try:
            result = _check(mode, label, answer, *validators)
        except Exception:
            # Some upstream parsers raise on malformed text. Never award a pass
            # or return model output as diagnostics.
            result = {"status": "checker_error"}
        print(json.dumps(result, allow_nan=False))


# A single warm interpreter per calling process keeps imports, NLTK and language
# profiles cached. A stalled checker can be killed even from a grading thread.
_lock = threading.Lock()
_session = None


def _close():
    global _session
    if _session is not None:
        pid, _, proc, channel = _session
        _session = None
        channel.close()
        if pid == os.getpid():
            proc.kill()
            proc.wait()


def _after_fork():
    global _lock
    _lock = threading.Lock()
    _close()


atexit.register(_close)
os.register_at_fork(after_in_child=_after_fork)


def _receive(channel, timeout):
    deadline = monotonic() + timeout
    data = bytearray()
    while not data.endswith(b"\n"):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError
        channel.settimeout(remaining)
        chunk = channel.recv(65536)
        if not chunk or len(data) + len(chunk) > _LIMIT:
            raise ConnectionError("IF checker failed")
        data.extend(chunk)
    return data


def _start(root):
    global _session
    if not root.is_dir():
        raise RuntimeError(f"Missing verifier cache {root}")
    nltk = root / "nltk_data"
    tokenizer_root = (nltk / "tokenizers/punkt_tab/english/collocations.tab").resolve().parents[3]
    env = {"LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "HOME": "/nonexistent", "JOBLIB_MULTIPROCESSING": "0",
           "NLTK_DATA": os.pathsep.join(map(str, (nltk, tokenizer_root)))}
    channel, child = socket.socketpair()
    with child:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-u", str(Path(__file__).resolve()), str(root)],
            cwd="/", env=env, stdin=child, stdout=child, stderr=subprocess.DEVNULL,
        )
    _session = (os.getpid(), root, proc, channel)
    try:
        if _receive(channel, 45) != b"ready\n":
            raise RuntimeError
    except (OSError, RuntimeError) as exc:
        _close()
        raise RuntimeError(f"Cannot load pinned IF checkers from {root}") from exc


def _call(mode, label, answer=None):
    root = Path(os.getenv("PS_DATA", "~/looplm-scaling/posttrain")).expanduser().resolve() / "if_sources"
    try:
        data = json.dumps([mode, label, answer], allow_nan=False, ensure_ascii=False).encode() + b"\n"
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("invalid checker input") from exc
    if len(data) > _LIMIT:
        raise ValueError("oversized checker input")
    with _lock:
        if _session is None or _session[1] != root:
            _close()
            _start(root)
        channel = _session[3]
        try:
            deadline = monotonic() + _TIMEOUT
            channel.settimeout(_TIMEOUT)
            channel.sendall(data)
            return json.loads(_receive(channel, deadline - monotonic()))
        except (OSError, RuntimeError, ValueError):
            _close()
            raise


def normalize(raw: dict) -> dict:
    """Validate the Dolci training bundle and retain only its scoring inputs."""
    if not isinstance(raw, dict):
        raise ValueError("expected a Dolci row")
    result = _call("normalize", raw.get("ground_truth", raw))
    if "status" in result:
        raise ValueError(result.get("error", result["status"]))
    return result


def _final(answer, train):
    if not isinstance(answer, str) or len(answer) > 128 * 1024 or "\0" in answer:
        return ""
    if re.search(r"[\ud800-\udfff]", answer):
        return ""
    if train:
        answer = answer.replace("<|assistant|>", "")
    if "</think>" in answer:
        answer = answer.rsplit("</think>", 1)[1].strip()
    if "<think>" in answer:
        return ""
    if train or "<answer>" in answer or "</answer>" in answer:
        answer = answer.replace("<answer>", "").replace("</answer>", "").strip()
    return answer if answer.strip() else ""


def _grade(mode, answer, truth):
    train = mode == "train"
    answer = _final(answer, train)
    if answer:
        try:
            result = _call(mode, truth, answer)
        except TimeoutError:
            result = {"status": "timeout"}
        except ValueError:
            result = {"status": "invalid_truth"}
        except OSError:
            result = {"status": "checker_error"}
    else:
        result = {"status": "invalid_answer"}
    status = result.get("status")
    ids = truth.get("instruction_id_list") if isinstance(truth, dict) else None
    failed = [False] * len(ids) if isinstance(ids, list) else []
    flags = result.get("flags", failed)
    passed = bool(flags) and all(flags)
    out = {"score": passed, "fraction": sum(flags) / max(len(flags), 1),
           "status": status or ("pass" if passed else "wrong")}
    if not train:
        loose = result.get("loose_flags", failed)
        out.update(flags=flags, loose_flags=loose, loose=bool(loose) and all(loose),
                   loose_fraction=sum(loose) / max(len(loose), 1))
    return out


def evaluate(answer: str, truth: dict) -> dict:
    """Strict Dolci reward and AllenAI's per-constraint mean."""
    return _grade("train", answer, truth)


def official(answer: str, row: dict, suite: str) -> dict:
    """Both official benchmark modes, with strict as the primary score."""
    if suite not in ("ifeval", "ifbench"):
        raise ValueError("unknown instruction suite")
    return _grade(suite, answer, row)


if __name__ == "__main__":
    _serve(Path(sys.argv[1]))

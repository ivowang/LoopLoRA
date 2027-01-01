"""Synthetic fixtures only. The private upstream bundle supplies the checkers."""

import json
import os
from pathlib import Path
import random
from time import monotonic

import pytest


ROOT = Path(os.getenv("PS_DATA", "~/looplm-scaling/posttrain")).expanduser()
cached = pytest.mark.skipif(
    not (ROOT / "if_sources").is_dir(), reason="Requires the pinned IF checker cache"
)


def bundle(*rules):
    return {"instruction_id": [k for k, _ in rules], "kwargs": [q for _, q in rules]}


def test_missing_bundle_is_an_infrastructure_error(tmp_path, monkeypatch):
    from . import instructions

    monkeypatch.setenv("PS_DATA", str(tmp_path))
    with pytest.raises(RuntimeError, match="if_sources"):
        instructions.normalize(bundle(("punctuation:no_comma", {})))


def test_cache_is_checked_before_import(tmp_path, monkeypatch):
    from . import instructions

    monkeypatch.setenv("PS_DATA", str(tmp_path))
    fake = tmp_path / "if_sources" / "deps" / "nltk.py"
    fake.parent.mkdir(parents=True)
    fake.write_text("raise AssertionError('unexpected import')")
    with pytest.raises(RuntimeError, match="pinned IF checkers"):
        instructions.normalize(bundle(("punctuation:no_comma", {})))


@cached
def test_dolci_extracts_only_json_constraints_without_mutating_row():
    from . import instructions

    b = bundle(("keywords:letter_frequency", {
        "letter": "n", "let_frequency": 4, "let_relation": "at least", "unused": None,
    }), ("punctuation:no_comma", None))
    expected = bundle(("keywords:letter_frequency", {
        "letter": "n", "let_frequency": 4, "let_relation": "at least",
    }), ("punctuation:no_comma", {}))
    for label in (repr([b]), json.dumps([json.dumps(b)]), b):
        raw = {"ground_truth": label, "outputs": [object()]}
        result = instructions.normalize(raw)
        assert json.loads(json.dumps(result, allow_nan=False)) == expected
        assert instructions.normalize(result) == expected
    assert b["kwargs"][1] is None


@cached
@pytest.mark.parametrize("bad", [
    {}, "not a label", "open('/tmp/no-file', 'w')", [],
    {"instruction_id": [], "kwargs": []},
    {"instruction_id": ["punctuation:no_comma"], "kwargs": []},
    bundle(("absent:rule", {})),
    bundle(("keywords:existence", {})),
    bundle(("keywords:existence", {"keywords": "word"})),
    bundle(("keywords:existence", {"keywords": [""]})),
    bundle(("keywords:existence", {"keywords": ["("]})),
    bundle(("keywords:word_once", {"keyword": "["})),
    bundle(("keywords:frequency", {"keyword": "word", "frequency": True,
                                   "relation": "at least"})),
    bundle(("punctuation:no_comma", {"extra": "x"})),
    bundle(("letters:letter_counting", {"N": 3, "relation": "less than"})),
    bundle(("length_constraints:nth_paragraph_first_word", {
        "nth_paragraph": 3, "num_paragraphs": 2, "first_word": "penguin",
    })),
])
def test_bad_or_random_training_targets_are_rejected(bad):
    from . import instructions

    with pytest.raises(ValueError):
        instructions.normalize({"ground_truth": bad})


@cached
def test_dolci_binary_score_and_fraction_use_only_the_final_answer():
    from . import instructions

    truth = instructions.normalize(bundle(
        ("keywords:existence", {"keywords": ["kiwi"]}), ("punctuation:no_comma", None),
    ))
    assert instructions.evaluate("<|assistant|><think>bad,</think><answer>KIWI</answer>", truth) == {
        "score": True, "fraction": 1.0, "status": "pass",
    }
    assert instructions.evaluate("<think>kiwi</think>pear", truth) == {
        "score": False, "fraction": 0.5, "status": "wrong",
    }
    assert instructions.evaluate("pear, plum", truth) == {
        "score": False, "fraction": 0.0, "status": "wrong",
    }
    assert instructions.evaluate("kiwi", bundle())["status"] == "invalid_truth"


@cached
def test_training_registry_uses_its_own_copy_and_keyword_rules():
    from . import instructions

    copy = bundle(("new:copy_span_idx", {"n_start": 1, "n_end": 2, "prompt_to_repeat": "AbCd"}))
    assert instructions.evaluate("bC", copy)["score"]
    assert not instructions.evaluate("b", copy)["score"]
    once = bundle(("keywords:word_once", {"keyword": "pear"}))
    assert instructions.evaluate("pear", once)["score"]
    assert not instructions.evaluate("pear pear", once)["score"]


def example(*rules, key=12):
    return {"key": key, "prompt": "Synthetic test", "instruction_id_list": [k for k, _ in rules],
            "kwargs": [q for _, q in rules]}


@pytest.mark.parametrize("answer", [
    "", " \n\t", None, "<think>incomplete", "<think>private</think>",
    "</think> <answer>  </answer>", "bad\0bytes", "\ud800", "a" * 131073,
], ids=["empty", "space", "none", "unfinished", "reasoning", "empty-tags",
        "nul", "surrogate", "oversized"])
def test_invalid_generation_never_passes_a_negative_constraint(answer):
    from . import instructions

    rule = ("punctuation:no_comma", {})
    assert instructions.evaluate(answer, bundle(rule)) == {
        "score": False, "fraction": 0.0, "status": "invalid_answer",
    }
    assert instructions.official(answer, example(rule), "ifeval") == {
        "score": False, "fraction": 0.0, "status": "invalid_answer",
        "flags": [False], "loose_flags": [False], "loose": False, "loose_fraction": 0.0,
    }


@cached
def test_ifeval_strict_and_loose_use_separate_prompt_and_instruction_scores():
    from . import instructions

    row = example(("punctuation:no_comma", {}), ("startend:quotation", {}))
    assert instructions.official('**"pear"**', row, "ifeval") == {
        "score": False, "fraction": 0.5, "status": "wrong",
        "flags": [True, False], "loose_flags": [True, True], "loose": True, "loose_fraction": 1.0,
    }
    assert instructions.official('<think>notes,</think>"pear"', row, "ifeval")["score"]
    assert not instructions.official('"pear, plum"', row, "ifeval")["loose"]


@cached
def test_ifbench_null_kwargs_ood_and_whitespace_are_preserved():
    from . import instructions

    row = example(("format:no_whitespace", {"N": None}),
                  ("ratio:stop_words", {"percentage": 0, "n": None}), key="9")
    original = json.dumps(row)
    assert instructions.official("kiwi", row, "ifbench")["score"]
    assert instructions.official("the", row, "ifbench")["flags"] == [True, False]
    assert instructions.official("kiwi\n", row, "ifbench") == {
        "score": False, "fraction": 0.5, "status": "wrong",
        "flags": [False, True], "loose_flags": [True, True], "loose": True, "loose_fraction": 1.0,
    }
    assert json.dumps(row) == original
    assert instructions.official("kiwi", row, "ifeval")["status"] == "invalid_truth"


@cached
@pytest.mark.parametrize("suite, rule, answer", [
    ("ifeval", "detectable_format:json_format", "[" * 5000 + "]" * 5000),
    ("ifbench", "custom:csv_quotes", '"StudentID"\t"Subject"\t"Grade"\t"Semester"\t"Score"\n'
     + '\t"b"\t"c"\t"d"\t"e"\n' * 3),
], ids=["deep-json", "empty-csv-field"])
def test_unparseable_generations_do_not_abort_evaluation(suite, rule, answer):
    from . import instructions

    result = instructions.official(answer, example((rule, {})), suite)
    assert result["status"] == "invalid_answer"
    assert not result["score"] and not result["loose"]


@cached
def test_ifbench_verb_tagger_works_with_writes_blocked():
    from . import instructions

    row = example(("words:start_verb", {}))
    assert instructions.official("Write a poem about rain.", row, "ifbench")["status"] == "pass"
    assert instructions.official("The child walks home.", row, "ifbench")["status"] == "wrong"


@cached
def test_ifeval_construction_is_reproducible_without_changing_caller_rng():
    from . import instructions

    row = example(("keywords:letter_frequency",
                   {"letter": "#", "let_relation": "at least", "let_frequency": 4}), key=1122)
    state = random.getstate()
    text = "the very long example with vowels and many letters in this sentence"
    first = instructions.official(text, row, "ifeval")
    assert first["status"] in ("pass", "wrong")
    assert first["flags"] == first["loose_flags"]
    for _ in range(8):
        assert instructions.official(text, row, "ifeval") == first
    assert random.getstate() == state


@cached
def test_malformed_official_data_cannot_pass_vacuously():
    from . import instructions

    row = example(("punctuation:no_comma", {}))
    for invalid in ({}, example(), {**row, "kwargs": []}, {**row, "prompt": None}):
        out = instructions.official("kiwi", invalid, "ifeval")
        assert not out["score"] and not out["loose"] and out["status"] == "invalid_truth"
    with pytest.raises(ValueError):
        instructions.official("kiwi", row, "unknown")


@cached
def test_worker_does_not_inherit_parent_home_or_enable_joblib_semaphores():
    from . import instructions

    instructions.normalize(bundle(("punctuation:no_comma", {})))
    worker = instructions._session[2]
    environ = Path(f"/proc/{worker.pid}/environ").read_bytes().split(b"\0")
    assert b"JOBLIB_MULTIPROCESSING=0" in environ
    assert b"HOME=/nonexistent" in environ


@cached
def test_hung_checker_has_hard_deadline_and_cold_restart(monkeypatch):
    from . import instructions

    import signal

    truth = instructions.normalize(bundle(("punctuation:no_comma", {})))
    worker = instructions._session[2]
    worker.send_signal(signal.SIGSTOP)
    start = monotonic()
    with monkeypatch.context() as patch:
        patch.setattr(instructions, "_TIMEOUT", 0.1)
        assert instructions.evaluate("pear", truth) == {
            "score": False, "fraction": 0.0, "status": "timeout",
        }
    assert worker.poll() is not None
    assert monotonic() - start < 3
    assert instructions.evaluate("pear", truth)["score"]

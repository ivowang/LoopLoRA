"""Per-task metrics on the common zero-to-one scale."""

from collections import Counter
from difflib import SequenceMatcher
import re
from statistics import fmean
from string import punctuation

PILOT_TASKS = frozenset({"snli", "trec"})
LONG15_TASKS = frozenset({
    "mnli", "cb", "wic", "copa", "qqp", "boolq", "rte", "imdb", "yelp", "amazon",
    "sst2", "dbpedia", "agnews", "multirc", "yahoo",
})
TRACE_EXACT_MATCH_TASKS = frozenset({"c-stance", "fomc", "numglue-cm", "numglue-ds"})
TRACE_METRICS = {
    "scienceqa": "accuracy",
    "meetingbank": "rouge-l",
    "py150": "edit_similarity",
    "20minuten": "sari",
}
_PUNCTUATION = str.maketrans("", "", punctuation)
_CODE_LITERAL = re.compile(r"<(?:STR|NUM|CHAR)_LIT:(.*?)>", re.DOTALL)


def task_metric(task: str) -> str:
    name = task.casefold()
    if name in PILOT_TASKS or name in TRACE_EXACT_MATCH_TASKS or name in LONG15_TASKS:
        return "accuracy"
    if name in TRACE_METRICS:
        return TRACE_METRICS[name]
    raise ValueError(f"No scorer for task {task!r}")


def _code_similarity(prediction: str, reference: str) -> float:
    def expand_literals(code: str) -> str:
        code = code.replace("<NUM_LIT>", "0").replace("<STR_LIT>", "").replace("<CHAR_LIT>", "")
        return _CODE_LITERAL.sub(r"\1", code)

    prediction = expand_literals(prediction)
    reference = expand_literals(reference)
    if not prediction or not reference:
        return 0.0
    # TRACE uses FuzzyWuzzy's integer ratio without the optional Levenshtein extension.
    return round(100 * SequenceMatcher(None, prediction, reference).ratio()) / 100


def _rouge_l(predictions: list[str], references: list[str]) -> float:
    from rouge import Rouge

    rouge = Rouge(metrics=["rouge-l"])
    scores = []
    for prediction, reference in zip(predictions, references, strict=True):
        if prediction.replace(".", "").strip() and reference.replace(".", "").strip():
            scores.append(rouge.get_scores(reference, prediction, avg=True)["rouge-l"]["f"])
    return sum(scores) / len(references)


def _ratio(numerator: float, denominator: int) -> float:
    return numerator / denominator if denominator else 1.0


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _sari_ngram(source: Counter, prediction: Counter, reference: Counter) -> float:
    kept = source & prediction
    correct_kept = kept & reference
    keep_precision = _ratio(sum(count / kept[gram] for gram, count in correct_kept.items()), len(kept))
    keep_recall = _ratio(sum(correct_kept.values()), sum((source & reference).values()))

    deleted = source - prediction
    correct_deleted = deleted - reference
    delete_precision = _ratio(sum(count / deleted[gram] for gram, count in correct_deleted.items()), len(deleted))

    added = prediction.keys() - source.keys()
    expected_added = reference.keys() - source.keys()
    correct_added = len(added & expected_added)
    add_precision = _ratio(correct_added, len(added))
    add_recall = _ratio(correct_added, len(expected_added))
    return (_f1(keep_precision, keep_recall) + delete_precision + _f1(add_precision, add_recall)) / 3


def _ngram_counts(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[start : start + n]) for start in range(len(tokens) - n + 1))


def _sari(predictions: list[str], records: list[dict]) -> float:
    """Single-reference form of the Hugging Face SARI metric used by TRACE."""
    from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

    tokenize = Tokenizer13a()
    scores = []
    for prediction, record in zip(predictions, records, strict=True):
        tokenized = [tokenize(value.lower()).split(" ") for value in (record["prompt"], prediction, record["target"])]
        ngram_scores = []
        for n in (1, 2, 3, 4):
            grams = [_ngram_counts(tokens, n) for tokens in tokenized]
            ngram_scores.append(_sari_ngram(*grams))
        scores.append(fmean(ngram_scores))
    return fmean(scores)


def _olora_normalize(answer: str) -> str:
    return " ".join(answer.lower().translate(_PUNCTUATION).split())


def score_task(task: str, predictions: list[str], records: list[dict]) -> float:
    """Score aligned generated answers against the prepared references."""
    metric = task_metric(task)
    if len(predictions) != len(records):
        raise ValueError("Expected one prediction per record, but predictions and records differ in length")
    if not records:
        return 0.0
    if metric == "sari":
        return _sari(predictions, records)
    references = [record["target"] for record in records]
    if metric == "rouge-l":
        return _rouge_l(predictions, references)
    if metric == "edit_similarity":
        return fmean(map(_code_similarity, predictions, references))
    name = task.casefold()
    if name == "scienceqa":
        predictions = [prediction[:1] for prediction in predictions]
        references = [reference[:1] for reference in references]
    elif name in PILOT_TASKS:
        predictions = [prediction.strip().casefold() for prediction in predictions]
        references = [reference.strip().casefold() for reference in references]
    elif name in LONG15_TASKS:
        predictions = list(map(_olora_normalize, predictions))
        references = list(map(_olora_normalize, references))
    return fmean(
        bool(prediction and prediction == reference)
        for prediction, reference in zip(predictions, references, strict=True)
    )

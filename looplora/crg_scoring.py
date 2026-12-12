"""Binary format and correctness checks for the CRG Algorithmic task stream."""

import json
import re
from string import ascii_uppercase

CRG_TASKS = (
    "base_conversion",
    "binary_alternation",
    "binary_matrix",
    "caesar_cipher",
    "cryptarithm",
    "isomorphic_strings",
    "jugs",
    "rotate_matrix",
    "string_manipulation",
    "ab",
)

_MAX_ANSWER_CHARS = 4096
_MAX_STRING_STATES = 4096
_WHITESPACE = " \t\r\n"
_EMPTY = "[]"
_INVALID = (False, False)
_BASE_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"
_INTEGER = re.compile(r"-1|[0-9]+")
_MATRIX_ROW = re.compile(r"[0-9]+(?:[ \t]+[0-9]+)*")
_CIPHER_TEXT = re.compile(r"[A-Z]+(?:[ \t]+[A-Z]+)*")
_ASSIGNMENT = re.compile(r"[ \t]*([A-Z])[ \t]*=[ \t]*([0-9])[ \t]*")
_JUG_MOVE = re.compile(r"(fill|empty|pour) ([A-Z])(?:->([A-Z]))?")
_STRING_RESULT = re.compile(r"[abcz]+")
_AB_TOKENS = frozenset(("A#", "#A", "B#", "#B"))


def _score_base_conversion(answer: str, metadata: dict) -> tuple[bool, bool]:
    base = metadata["target_base"]
    alphabet = _BASE_DIGITS[:base]
    if not answer or any(digit not in alphabet for digit in answer):
        return _INVALID
    source = metadata["source_repr"]
    if not source and metadata.get("decimal_value") == 0:
        source = "0"
    value = int(source, metadata["source_base"])
    digits = []
    while value:
        value, remainder = divmod(value, base)
        digits.append(alphabet[remainder])
    expected = "".join(reversed(digits)) or "0"
    return True, (answer.lstrip("0") or "0") == expected


def _score_binary_alternation(answer: str, metadata: dict) -> tuple[bool, bool]:
    if not _INTEGER.fullmatch(answer):
        return _INVALID
    string = metadata["string"]
    zeros = string.count("0")
    ones = len(string) - zeros
    if abs(zeros - ones) > 1:
        return True, answer == "-1"
    mismatches = string[::2].count("1") + string[1::2].count("0")
    if ones > zeros:
        mismatches = len(string) - mismatches
    elif ones == zeros:
        mismatches = min(mismatches, len(string) - mismatches)
    return True, (answer.lstrip("0") or "0") == str(mismatches // 2)


def _parse_json(answer: str) -> object:
    try:
        return json.loads(answer)
    except (ValueError, RecursionError):
        return None


def _parse_matrix(answer: str, size: int) -> list[list[int]] | None:
    if answer.startswith("["):
        matrix = _parse_json(answer)
    else:
        rows = [row.strip(" \t\r") for row in answer.split("\n")]
        if not all(_MATRIX_ROW.fullmatch(row) for row in rows):
            return None
        try:
            matrix = [[int(cell) for cell in row.split()] for row in rows]
        except ValueError:
            return None
    if not isinstance(matrix, list) or len(matrix) != size:
        return None
    if any(
        not isinstance(row, list) or len(row) != size or any(type(cell) is not int or cell < 0 for cell in row)
        for row in matrix
    ):
        return None
    return matrix


def _score_binary_matrix(answer: str, metadata: dict) -> tuple[bool, bool]:
    matrix = metadata["matrix"]
    size = len(matrix)
    prediction = _parse_matrix(answer, size)
    if prediction is None:
        return _INVALID
    zeros = [(row, col) for row in range(size) for col in range(size) if matrix[row][col] == 0]
    expected = [
        [min(abs(row - zero_row) + abs(col - zero_col) for zero_row, zero_col in zeros) for col in range(size)]
        for row in range(size)
    ]
    return True, prediction == expected


def _score_caesar_cipher(answer: str, metadata: dict) -> tuple[bool, bool]:
    if not _CIPHER_TEXT.fullmatch(answer):
        return _INVALID
    rotation = metadata["rotation"] % 26
    alphabet = ascii_uppercase
    decode = str.maketrans(alphabet, alphabet[-rotation:] + alphabet[:-rotation])
    expected = metadata["cipher_text"].translate(decode)
    return True, " ".join(answer.split()) == expected


def _score_cryptarithm(answer: str, metadata: dict) -> tuple[bool, bool]:
    mapping = {}
    for assignment in answer.split(","):
        match = _ASSIGNMENT.fullmatch(assignment)
        if not match:
            return _INVALID
        letter, digit = match.groups()
        if letter in mapping:
            return _INVALID
        mapping[letter] = int(digit)

    words = (*metadata["words_letters"], metadata["result_letters"])
    if mapping.keys() != set("".join(words)):
        return _INVALID
    if len(set(mapping.values())) != len(mapping):
        return True, False
    if not metadata.get("allow_leading_zero", False) and any(mapping[word[0]] == 0 for word in words):
        return True, False
    numbers = [int("".join(str(mapping[letter]) for letter in word)) for word in words]
    return True, sum(numbers[:-1]) == numbers[-1]


def _score_isomorphic_strings(answer: str, metadata: dict) -> tuple[bool, bool]:
    if answer not in ("True", "False"):
        return _INVALID
    left, right = metadata["words"]
    isomorphic = len(left) == len(right) and len(set(zip(left, right))) == len(set(left)) == len(set(right))
    return True, answer == str(isomorphic)


def _score_jugs(answer: str, metadata: dict) -> tuple[bool, bool]:
    moves = _parse_json(answer)
    if not isinstance(moves, list):
        return _INVALID
    puzzle = metadata["puzzle"]
    capacities = {chr(ord("A") + index): capacity for index, capacity in enumerate(puzzle["jug_capacities"])}
    amounts = dict.fromkeys(capacities, 0)
    for move in moves:
        if not isinstance(move, str):
            return _INVALID
        match = _JUG_MOVE.fullmatch(move)
        if not match:
            return _INVALID
        operation, source, destination = match.groups()
        if source not in amounts:
            return _INVALID
        if operation == "pour":
            if destination not in amounts or destination == source:
                return _INVALID
            poured = min(amounts[source], capacities[destination] - amounts[destination])
            amounts[source] -= poured
            amounts[destination] += poured
        else:
            if destination is not None:
                return _INVALID
            amounts[source] = capacities[source] if operation == "fill" else 0
    return True, puzzle["target"] in amounts.values()


def _score_rotate_matrix(answer: str, metadata: dict) -> tuple[bool, bool]:
    matrix = metadata["matrix"]
    size = len(matrix)
    prediction = _parse_matrix(answer, size)
    if prediction is None:
        return _INVALID
    for _ in range(metadata["num_rotations"] % 4):
        matrix = [[matrix[size - col - 1][row] for col in range(size)] for row in range(size)]
    return True, prediction == matrix


# Reasoning Gym v0.1.24 identifies the selected rules by their descriptions.
# Each rule returns None when it does not apply, including when the result could be empty.
_STRING_RULES = {
    "If the string prefix is 'ab', replace it with 'ca'.": (
        lambda text: "ca" + text[2:] if text.startswith("ab") else None
    ),
    "If the string suffix is 'ac', replace it with 'cb'.": (
        lambda text: text[:-2] + "cb" if text.endswith("ac") else None
    ),
    "If the string prefix is 'bc', delete the first two characters and append 'aa' to the end.": (
        lambda text: text[2:] + "aa" if text.startswith("bc") else None
    ),
    "If the string suffix is 'bb', delete the last two characters.": (
        lambda text: text[:-2] if text.endswith("bb") else None
    ),
    "If the string prefix is 'cb', replace it with 'aa' and delete the last character.": (
        lambda text: "aa" + text[2:-1] if text.startswith("cb") else None
    ),
    "If the string prefix is 'ca', replace it with 'bb' and append 'c' to the end.": (
        lambda text: "bb" + text[2:] + "c" if text.startswith("ca") else None
    ),
    "If the string suffix is 'cc', replace it with 'b' and prepend 'a' to the start.": (
        lambda text: "a" + text[:-2] + "b" if text.endswith("cc") else None
    ),
    "If the string prefix is 'aa', remove the first character.": (
        lambda text: text[1:] if text.startswith("aa") else None
    ),
    "If the string contains 'abc', replace the first occurrence with 'cab'.": (
        lambda text: text.replace("abc", "cab", 1) if "abc" in text else None
    ),
    "If the string contains 'bca', delete the first occurrence entirely.": (
        lambda text: text.replace("bca", "", 1) if "bca" in text else None
    ),
    "If the string ends with 'ba', replace it with 'ab'.": (
        lambda text: text[:-2] + "ab" if text.endswith("ba") else None
    ),
    "If the string starts with 'cc', remove the first two characters.": (
        lambda text: text[2:] if text.startswith("cc") else None
    ),
    "If the string contains 'acb', replace the first occurrence with its reverse ('bca').": (
        lambda text: text.replace("acb", "bca", 1) if "acb" in text else None
    ),
    "If the string ends with 'ca', remove the last character.": (
        lambda text: text[:-1] if text.endswith("ca") else None
    ),
    "If the string starts with 'bb', remove the second character.": (
        lambda text: text[0] + text[2:] if text.startswith("bb") else None
    ),
    "If the string ends with 'aa', replace it with 'cc'.": (
        lambda text: text[:-2] + "cc" if text.endswith("aa") else None
    ),
    "If the string contains 'ca' (not at the start), remove the first occurrence found after the first character.": (
        lambda text: text[0] + text[1:].replace("ca", "", 1) if "ca" in text[1:] else None
    ),
    "If the string contains an even number of 'b's (and at least one 'b'), append 'ab' at the end.": (
        lambda text: text + "ab" if "b" in text and text.count("b") % 2 == 0 else None
    ),
    "If the string length is greater than 15, remove the middle character.": (
        lambda text: text[: len(text) // 2] + text[len(text) // 2 + 1 :] if len(text) > 15 else None
    ),
    "If the string starts with 'ac', replace the first two characters with 'zz'.": (
        lambda text: "zz" + text[2:] if text.startswith("ac") else None
    ),
}


def _score_string_manipulation(answer: str, metadata: dict) -> tuple[bool, bool]:
    if answer != _EMPTY and not _STRING_RESULT.fullmatch(answer):
        return _INVALID
    rules = [_STRING_RULES[description] for description in metadata["selected_rules"]]
    text = metadata["string"]
    seen = {text}
    state_limit = len(metadata["states"]) if "states" in metadata else _MAX_STRING_STATES
    for _ in range(state_limit):
        next_text = None
        for rule in rules:
            next_text = rule(text)
            if next_text is not None:
                break
        if next_text is None or next_text in seen:
            return True, answer == (text or _EMPTY)
        seen.add(next_text)
        text = next_text
    raise ValueError("String manipulation exceeded the recorded state count or default step limit")


def _score_ab(answer: str, metadata: dict) -> tuple[bool, bool]:
    tokens = [] if answer == _EMPTY else re.split(r"[ \t]+", answer)
    if any(token not in _AB_TOKENS for token in tokens):
        return _INVALID
    waiting, finished = [], []
    for token in metadata["initial_program"]:
        if token.endswith("#"):
            waiting.append(token)
            continue
        # A right token crosses unmatched left tokens until it finds its nearest match.
        for index in range(len(waiting) - 1, -1, -1):
            if waiting[index] == token[::-1]:
                waiting.pop(index)
                break
        else:
            finished.append(token)
    return True, tokens == finished + waiting


_SCORERS = {
    "base_conversion": _score_base_conversion,
    "binary_alternation": _score_binary_alternation,
    "binary_matrix": _score_binary_matrix,
    "caesar_cipher": _score_caesar_cipher,
    "cryptarithm": _score_cryptarithm,
    "isomorphic_strings": _score_isomorphic_strings,
    "jugs": _score_jugs,
    "rotate_matrix": _score_rotate_matrix,
    "string_manipulation": _score_string_manipulation,
    "ab": _score_ab,
}


def score_crg_example(task: str, prediction: str | None, record: dict) -> tuple[bool, bool]:
    """Return (format valid, correct) using the prepared record's input metadata."""
    scorer = _SCORERS.get(task.casefold())
    if scorer is None:
        raise ValueError(f"No CRG scorer for task {task!r}")
    if not isinstance(prediction, str) or len(prediction) > _MAX_ANSWER_CHARS:
        return _INVALID
    return scorer(prediction.strip(_WHITESPACE), record["metadata"])

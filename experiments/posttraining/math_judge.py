"""Final boxed math answer. Never use a Python expression evaluator on text."""

from fractions import Fraction
from functools import lru_cache
import re


def boxed(text):
    pos = text.rfind(r"\boxed")
    if pos < 0:
        return None
    suffix = text[pos + 6 :].lstrip()
    if not suffix.startswith("{"):
        return None
    depth = 0
    for j, char in enumerate(suffix):
        if j and suffix[j - 1] == "\\":
            continue
        depth += (char == "{") - (char == "}")
        if depth == 0:
            return suffix[1:j].strip() or None
    return None


def clean(x):
    x = x.strip().strip("$").strip().replace("−", "-")
    return x.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").strip()


def normalize(row):
    ref = clean(str(row.get("ground_truth") or ""))
    if not ref or len(ref) > 512:
        raise ValueError("No usable mathematical reference")
    return {"gold": ref}


def number(x):
    x = re.sub(r"(?:\^\s*(?:\\circ|\{\\circ\})|°)$", "", x).rstrip()
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", x):
        x = x.replace(",", "")
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", x):
        return Fraction(x)
    f = re.fullmatch(r"([-+]?)\\frac\{([-+]?\d+)\}\{([-+]?\d+)\}", x)
    if not f:
        f = re.fullmatch(r"([-+]?)(\d+)\s*/\s*([-+]?\d+)", x)
    if f and int(f[3]):
        return (-1 if f[1] == "-" else 1) * Fraction(int(f[2]), int(f[3]))
    return None


def eligible(x):
    # Limit the algebraic fallback. No free-form strings or nested powers.
    return (
        len(x) <= 160
        and x.count("{") <= 14
        and x.count("^") <= 4
        and not re.search(
            r"__|[;'\x22`!#$%&]|\\(?:text|operatorname|begin|end|overline)"
            r"|\d{12}|\^\s*\{?\s*[-+]?\d{3}|"
            r"\^[^+\-*/=,]*\^|[a-zA-Z]{14,}",
            x,
        )
        and not re.search(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", "", x))
    )


@lru_cache(maxsize=4096)
def symbolic(x):
    from math_verify import parse, LatexExtractionConfig

    return parse(
        "$" + x + "$",
        extraction_config=(LatexExtractionConfig(),),
        fallback_mode="no_fallback",
        parsing_timeout=1,
    )


def equal(pred, gold):
    if pred == gold:
        return True
    if not pred or len(pred) > 512:
        return False
    p, g = number(pred), number(gold)
    if p is not None and g is not None:
        return p == g
    if (
        not eligible(pred)
        or not eligible(gold)
        or re.search(r"\\(?:approx|simeq|sim|to|Rightarrow|implies)\b|≈", pred)
        or (g is not None and not arithmetic(pred))
    ):
        return False
    from math_verify import verify

    lhs, rhs = symbolic(gold), symbolic(pred)
    return bool(lhs and rhs and verify(lhs, rhs, strict=True, timeout_seconds=1))


def arithmetic(text):
    """The fallback parser can otherwise discard an unrelated expression suffix."""
    allowed = r"\\(?:frac|sqrt|left|right|cdot|times|div|pi|sin|cos|tan|log|ln|binom)\b"
    rest = re.sub(allowed, "", text)
    return re.fullmatch(r"[0-9.\s+*/^(){}\[\]|-]+", rest) is not None


def evaluate(answer, truth):
    final = answer.rsplit("</think>", 1)[-1]
    value = None if "<think>" in final else boxed(final)
    if not value:
        return {"score": False, "status": "invalid_answer"}
    ok = equal(clean(value), truth["gold"])
    return {"score": ok, "status": "pass" if ok else "wrong"}

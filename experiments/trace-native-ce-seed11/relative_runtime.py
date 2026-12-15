"""Bind the optional Inkling training path to its numerical and timing controls."""

from contextlib import contextmanager
from math import isfinite
from pathlib import Path

from looplora.deferred import _read_json
from looplora.run import dataset_hash
from . import inkling_relative_bias as bias, storage_preflight as replay


PREFLIGHT = Path(__file__).parent / "preflight"
REFERENCE = PREFLIGHT / "inkling-single-receipt.json"
CONTROL = PREFLIGHT / "inkling-relative-receipt.json"
SHAPES = {"8x139", "1x2048", "1x2080", "2x977", "1x1", "1x1024"}
ORDER = ("native", "bias", "both", "native", "bias", "both", "both", "bias", "native")


def signature():
    return {"bias_sha256": dataset_hash(Path(bias.__file__)),
            "probe_sha256": dataset_hash(Path(__file__).with_name("relative_probe.py"))}


def selected(receipt):
    return bool({"bias_sha256", "probe_sha256", "timings", "microtest", "calls"} & receipt.keys())


def verified_calls(counts):
    return counts.get("optimized", 0) >= 48 and counts.get("fallback") == 0


def timed(row):
    return all(isfinite(row.get(k, 0.)) and row.get(k, 0.) > 0. for k in ("forward", "backward"))


def validate(data):
    if (data.get("status") != "passed" or data.get("reference_sha256") != dataset_hash(REFERENCE)
            or any(data.get(key) != value for key, value in signature().items())
            or not verified_calls(data.get("calls", {}))):
        raise ValueError("Unverified relative-bias implementation or execution.")
    reference = _read_json(REFERENCE)
    if set(data["methods"]) != set(reference["methods"]):
        raise ValueError("Incomplete single-card replay.")
    total = 0
    for name, method in data["methods"].items():
        total += method.get("optimized_calls", 0)
        ref = reference["methods"][name]["stages"]
        if (method.get("optimized_calls", 0) < 48 or set(method["stages"]) != {"1", "2"}
                or any(row.get(k) != ref[i][k] for i, row in method["stages"].items() for k in ("content", "reference"))):
            raise ValueError(f"Incomplete or changed training state for {name}.")
    if data["calls"]["optimized"] < total:
        raise ValueError("Inconsistent optimized layer count.")
    for key in ("long_sequences", "single_gpu_diagnostics", "scienceqa"):
        for_test = replay.without_runtime(data[key])
        expected = replay.without_runtime(reference[key])
        if key == "scienceqa":
            for value in (*for_test.values(), *expected.values()):
                value.pop("reserved_bytes", None)
        if for_test != expected:
            raise ValueError(f"Changed outputs or gradients at {key}.")
    times = data.get("microtest", {})
    if (set(times) != SHAPES or any(set(info) != {"native", "direct"}
                                    or not all(map(timed, info.values())) for info in times.values())):
        raise ValueError("Incomplete indexing microbenchmarks.")
    trials = data.get("timings", {})
    if (len(trials) != 3 or "MeetingBank-1x2048" not in trials
            or sum(key.startswith("MeetingBank-") for key in trials) != 2
            or sum(key.startswith("FOMC-") for key in trials) != 1):
        raise ValueError("Incomplete real microbatch comparison.")
    savings = {}
    for key, rows in trials.items():
        if tuple(row.get("mode") for row in rows) != ORDER or len(rows[0].get("logits", [])) != 1:
            raise ValueError(f"Incomplete comparison for {key}.")
        for i, row in enumerate(rows):
            if (not timed(row) or (i < 3 and row.get("logits") != rows[0]["logits"])
                    or (row["mode"] != "native" and not verified_calls(row.get("calls", {})))
                    or any(row.get(field) != rows[0][field] for field in ("loss", "gradients", "rng"))):
                raise ValueError(f"Changed logits, loss, gradient or random state at {key}.")
        measured = rows[3:]
        elapsed = {mode: sum(row["forward"] + row["backward"] for row in measured if row["mode"] == mode)
                   for mode in ("native", "both")}
        savings[key] = elapsed["native"] - elapsed["both"]
    if savings["MeetingBank-1x2048"] <= 0 or sum(savings.values()) <= 0:
        raise ValueError("The candidate did not reduce observed long-sequence and combined training time.")


def metadata():
    return {**signature(), "runtime_sha256": dataset_hash(Path(__file__))}


def check_record(record):
    if not verified_calls(record.get("calls", {})) or any(record.get(k) != v for k, v in metadata().items()):
        raise ValueError("Incomplete relative-bias activation record.")


def verify_control(receipt, digest=None):
    if selected(receipt):
        validate(receipt)
        if _read_json(CONTROL) != receipt or (digest is not None and digest != dataset_hash(CONTROL)):
            raise ValueError("Expected the published single-card acceleration receipt.")


def verify_binding(record, proof):
    accelerated = CONTROL.exists() and proof == dataset_hash(CONTROL)
    if accelerated != ("relative_bias" in record):
        raise ValueError("The execution record does not match the admitted runtime.")
    if accelerated:
        check_record(record["relative_bias"])


def proof_digest(record):
    """A fresh storage replay has its own timings and checkpoint file hashes."""
    from .comparison import json_digest
    if "local_replay" in record:
        data = record["local_replay"]
        reference = _read_json(REFERENCE)
        if (selected(data) or "relative_bias" in record or data.get("status") != "passed"
                or json_digest(data) != record["preflight_sha256"]
                or data["weights"]["state_sha256"] != reference["weights"]["state_sha256"]
                or data["provenance"]["files"] != reference["provenance"]["files"]
                or set(data["methods"]) != set(reference["methods"])
                or any(data["methods"][arm]["stages"][i]["content"] != info["stages"][i]["content"]
                       for arm, info in reference["methods"].items() for i in ("1", "2"))):
            raise ValueError("The fresh storage replay differs from the published checkpoints.")
        return record["preflight_sha256"]
    proof = CONTROL if "relative_bias" in record else REFERENCE
    if not proof.is_file():
        raise ValueError("Missing published storage preflight.")
    return dataset_hash(proof)


@contextmanager
def activate(backend, receipt, record):
    if not selected(receipt):
        yield
        return
    verify_control(receipt)
    with bias.optimized(backend) as counts:
        record["relative_bias"] = {**metadata(), "calls": counts}
        yield
        check_record(record["relative_bias"])
        validate(receipt)

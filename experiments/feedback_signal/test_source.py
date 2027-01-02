"""Read only audited metadata. Independently verify pairing, seals and logical prefixes."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from experiments.order_scale.design import Run, path
from .conftest import encoded


def test_full_checks_settings_across_seeds(archive):
    from experiments.feedback_signal.source import extract
    from experiments.posttraining.common import digest
    from experiments.order_scale.design import training

    for run in training():
        if run.seed != 307 or not run.rl:
            continue
        root = run.folder
        config = json.loads(archive[root / "config.json"])
        config["settings"]["warmup"] = 16
        archive[root / "config.json"] = encoded(config)
        for name, value in (("complete", config), ("audit", digest(config))):
            file = root / f"{name}.json"
            archive[file] = encoded(dict(json.loads(archive[file]), signature=value))
    with pytest.raises(ValueError, match="Changed study configuration"):
        extract()


def test_partial_scope_and_privacy(archive):
    from experiments.feedback_signal.source import extract

    data = extract(main_seed=211)
    assert set(data) == {"work", "histograms", "paired"}
    assert len(data["work"]) == 3 * 192 // 16
    assert {r["objective"] for r in data["work"]} == {"rl"}
    assert len(data["histograms"]) == 3 * 3 * 16
    assert len(data["paired"]) == 2 * 3 * 4
    assert {r["seed"] for rows in data.values() for r in rows} == {211}
    public = json.dumps(data)
    for secret in ("private-", "uid", "signature", "in-memory", "arm", "adapter", "digest"):
        assert secret not in public
    assert len(extract(main_seed=307, with_sft=True)["work"]) == 6 * 192 // 16


def test_complete_records_private_suffixes_only(complete):
    assert len(complete["work"]) == 2 * 4320 // 16
    assert len(complete["histograms"]) == 51840 // 48
    assert len(complete["paired"]) == 3 * 2 * 3 * 4
    for h in complete["histograms"]:
        assert sum(h[f"c{i}"] for i in range(9)) == 48
        assert not (h["order"] in ("MIC", "MCI16", "MCI32") and h["domain"] == "math")


def test_not_yet_replayed_is_not_evidence(archive):
    from experiments.feedback_signal.source import extract

    del archive[Run(211, "rl", "RR").folder / "audit.json"]
    with pytest.raises(ValueError, match="211-rl-RR") as error:
        extract(main_seed=211)
    assert "in-memory" not in str(error.value)


def test_replay_variance_blocks_extraction(archive, monkeypatch):
    from experiments.feedback_signal.source import extract

    original = Path.glob

    def glob(folder, pattern):
        if folder.name == "replay-variance":
            yield folder / "issue.json"
        else:
            yield from original(folder, pattern)

    monkeypatch.setattr(Path, "glob", glob)
    with pytest.raises(ValueError, match="replay"):
        extract(main_seed=211)


@pytest.mark.parametrize(
    "item,regex",
    [
        ("journal", "journal"),
        ("seal", "seal"),
        ("audit", "replay"),
        ("physical", "work"),
        ("groups", "hash"),
        ("domain", "domain"),
        ("swapped", "order"),
        ("tokens", "tokens"),
        ("prefix", "prefix"),
    ],
)
def test_misalignment_is_rejected_even_when_group_hash_is_updated(archive, item, regex):
    from experiments.feedback_signal.source import extract

    run = Run(211, "rl", "MIC" if item == "prefix" else "RR")
    receipt = run.folder / "audit.json"
    audit = json.loads(archive[receipt])
    if item == "journal":
        p = path(run, 14)
        archive[p] = encoded(dict(json.loads(archive[p]), tokens=123))
    elif item == "seal":
        f = run.folder / "complete.json"
        archive[f] = encoded(dict(json.loads(archive[f]), adapter="stale"))
    elif item == "audit":
        audit["replayed"] -= 8
    elif item == "physical":
        audit["physical"]["tokens"] += 1
    else:
        f = run.folder / "groups.json"
        groups = json.loads(archive[f])
        if item == "domain":
            groups[0]["domain"] = "if"
        elif item == "swapped":
            groups[0], groups[1] = groups[1], groups[0]
        elif item == "prefix":
            # Keep the same batch totals and all margins.
            groups[0]["tokens"] += 1
            groups[1]["tokens"] -= 1
        else:
            groups[0]["tokens"] += 1
        archive[f] = encoded(groups)
        if item != "groups":
            audit.update(groups=sha256(archive[f]).hexdigest())
    archive[receipt] = encoded(audit)
    with pytest.raises(ValueError, match=regex):
        extract(main_seed=None if item == "prefix" else 211)


def test_step_time_sums_tolerate_roundoff_between_python_versions(archive):
    from experiments.feedback_signal.source import extract

    name = Run(211, "rl", "RR").folder / "audit.json"
    audit = json.loads(archive[name])
    audit["active_s"] += 1e-11
    archive[name] = encoded(audit)
    extract(main_seed=211)
    audit["active_s"] += 0.01
    archive[name] = encoded(audit)
    with pytest.raises(ValueError, match="work"):
        extract(main_seed=211)


def test_unregistered_group_fields_are_rejected_without_echoing_values(archive):
    from experiments.feedback_signal.source import extract

    root = Run(211, "rl", "RR").folder
    groups = json.loads(archive[root / "groups.json"])
    groups[0]["unregistered"] = "do-not-echo"
    payload = encoded(groups)
    archive[root / "groups.json"] = payload
    audit = json.loads(archive[root / "audit.json"])
    archive[root / "audit.json"] = encoded(dict(audit, groups=sha256(payload).hexdigest()))
    with pytest.raises(ValueError, match="group") as caught:
        extract(main_seed=211)
    assert "do-not-echo" not in str(caught.value)


@pytest.mark.parametrize(
    "change,pattern",
    [
        ("sampling", "sampling"),
        ("initial", "configuration"),
        ("corpus", "configuration"),
        ("sft_order", "order"),
        ("flags", "reward"),
    ],
)
def test_self_consistent_but_unmatched_receipts_still_fail(archive, change, pattern):
    from experiments.feedback_signal.source import extract
    from experiments.posttraining.common import digest

    objective = "sft" if change in ("initial", "sft_order") else "rl"
    run = Run(211, objective, "RR")
    root = run.folder
    config = json.loads(archive[root / "config.json"])
    seal = json.loads(archive[root / "complete.json"])
    audit = json.loads(archive[root / "audit.json"])
    rows = [json.loads(archive[path(run, t)]) for t in range(1, run.steps + 1)]
    if change == "sampling":
        config["settings"]["sampling_stream"] = "different"
    elif change == "initial":
        config["initial"] = audit["initial"] = "different"
    elif change == "corpus":
        config["corpus"] = "different"
    elif change == "sft_order":
        rows[0]["prompts"].reverse()
        config["order"] = audit["order"] = digest([r["prompts"] for r in rows])
    else:
        rows[0]["domains"]["math"]["mixed"] = -1
    seal["signature"] = config
    seal["steps"] = audit["trajectory"] = digest(rows)
    audit["signature"] = digest(config)
    archive[path(run, 1)] = encoded(rows[0])
    archive[root / "config.json"] = encoded(config)
    archive[root / "complete.json"] = encoded(seal)
    archive[root / "audit.json"] = encoded(audit)
    with pytest.raises(ValueError, match=pattern):
        extract(main_seed=211, with_sft=True)


def test_shared_but_wrong_engine_seed_is_rejected(archive):
    from experiments.feedback_signal.source import extract
    from experiments.posttraining.common import digest

    for order in ("MCI", "RR", "MIX"):
        root = Run(211, "rl", order).folder
        config = json.loads(archive[root / "config.json"])
        config["settings"]["engine_seed"] = 211
        archive[root / "config.json"] = encoded(config)
        for name, value in (("complete", config), ("audit", digest(config))):
            file = root / f"{name}.json"
            archive[file] = encoded(dict(json.loads(archive[file]), signature=value))
    with pytest.raises(ValueError, match="sampling"):
        extract(main_seed=211)

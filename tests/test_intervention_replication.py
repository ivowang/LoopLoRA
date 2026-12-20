from importlib import import_module
from types import SimpleNamespace

import pytest

PACKAGE = "experiments.loop-interventions-seed11."


def test_five_levels_and_two_repeat_endpoints_stay_in_the_same_run():
    replay = import_module(PACKAGE + "replicate")
    ev = import_module(PACKAGE + "evaluate")
    for m in ("ouro", "inkling"):
        plan = replay.inventory(m)
        assert len(plan) == 167
        assert list(plan)[:2] == ["zero", "raw"]
        assert list(plan)[-2:] == ["repeat-raw", "repeat-zero"]
        assert {k: v for k, v in plan.items() if not k.startswith("repeat-")} == ev.conditions(
            m, "primary"
        ) | ev.conditions(m, "gain")
        assert plan["repeat-zero"] == plan["zero"] and plan["repeat-raw"] == plan["raw"]


def test_process_proof_requires_all_weights_and_both_repeats():
    r = import_module(PACKAGE + "replicate")
    plan = r.inventory("ouro")
    codes = {k: f"{i:064x}" for i, k in enumerate(plan)}
    for k in ("zero", "raw"):
        codes["repeat-" + k] = codes[k]
    r.validate(plan, codes)
    for invalid in [
        dict(list(codes.items())[:-1]),
        codes | {"repeat-raw": codes["zero"]},
        codes | {"raw": "no-hash"},
        codes | {"extra": codes["raw"]},
    ]:
        with pytest.raises(ValueError):
            r.validate(plan, invalid)


def test_process_wrapper_disallows_overlapping_or_unverified_calls(monkeypatch):
    r = import_module(PACKAGE + "replicate")
    be = SimpleNamespace(
        config={}, tokenizer=None, restore=lambda bank: None, predict_details=lambda *a: "answers"
    )
    pair = SimpleNamespace(tasks=["prior", "next"], model="ouro", depth=4, i=1, k=2)
    checks = iter(["a" * 64, "a" * 64, "b" * 64, "c" * 64])
    monkeypatch.setattr(r, "check_fold", lambda *a: next(checks))
    v = r.Checked(be, pair, ["zero", "raw"])
    with pytest.raises(ValueError):
        v.predict_details([], 4, "prior")
    v.restore({})
    with pytest.raises(ValueError):
        v.restore({})
    with pytest.raises(ValueError):
        v.predict_details([], 4, "next")
    assert v.predict_details([], 4, "prior") == "answers"
    assert v.predict_details([], 4, "next") == "answers"
    assert v.projections == {"zero": "a" * 64}
    v.restore({})
    v.predict_details([], 4, "prior")
    with pytest.raises(ValueError):
        v.predict_details([], 4, "next")


def test_replay_cannot_change_trained_targets_or_any_reference_kl():
    import numpy as np

    report = import_module(PACKAGE + "replication_report")
    path = dict(
        old=np.tile([0, 1, 3, 4, 5], (8, 1)),
        new=np.tile([0, 1, 3, 4, 5], (9, 1)),
        L=np.tile([0, 0.2, 0.7, 1, 2], (8, 1)),
    )
    new = path | dict(old=path["old"] * 3, new=path["new"] * 2)
    raw = np.full(9, 5.0)
    fit = report.compare_fit(path, new, raw, raw, 0.8, 0)
    assert fit["original"]["fit"]["alpha"] == 0.75
    assert fit["refit"]["fit"]["alpha"] == 0.375
    assert fit["tv"] == 1
    # Index 3 at unit mass moves to a mixture on indices 1 and 2.
    assert np.array_equal(fit["fixed"]["L"], fit["original"]["L"])
    assert fit["fixed"]["new"].tolist() == [8] * 3
    assert fit["fixed"]["old"].tolist() == [12] * 2
    assert fit["refit"]["new"].tolist() == [4] * 3
    with pytest.raises(ValueError):
        report.compare_fit(path, new | dict(L=new["L"] * 1.01), raw, raw, 0.8, 0)


def test_replay_preserves_original_success_when_replay_misses_target():
    import numpy as np

    report = import_module(PACKAGE + "replication_report")
    q = np.array([[0, 1, 2, 3, 4]] * 9, dtype=float)
    path = dict(old=q, new=q, L=q)
    raw = q[:, -1]
    fit = report.compare_fit(path, path | dict(new=q / 10), raw, raw, 0.8, None)
    assert fit["tv"] is None
    assert fit["original"]["fit"]["reason"] == "matched"
    assert fit["refit"]["fit"]["reason"] == "unreached"
    np.testing.assert_allclose(fit["fixed"]["new"], 0.32)
    nofit = report.compare_fit(path, path, -raw, raw, 0.8, None)
    assert nofit["original"]["fit"]["reason"] == "nonpositive"
    assert nofit["refit"]["fit"]["reason"] == "matched"
    assert "fixed" not in nofit


def test_replay_compares_only_identical_support_and_weights_within_switch():
    import numpy as np

    report = import_module(PACKAGE + "replication_report")
    q = np.array([[0, 1, 2, 3, 4]] * 9, dtype=float)
    path = dict(old=q, new=q, L=q, loss=q)
    raw = q[:, -1]

    def example(fold, gain=0, fail=False):
        x = q.copy()
        x[:, 1:] += gain
        p = path | dict(old=x)
        return report.compare_fit(p, p | dict(new=q * (0.1 if fail else 1)), raw, raw, 0.8, fold)

    folds = [[(example(f, 1 if f == 0 else 0), example(f, fail=f == 3)) for f in range(4)]]
    folds.append([(example(f, 2), example(f)) for f in range(4)])
    stats = report.pooled(folds, common=True)
    assert (stats["n"], stats["folds"], stats["complete"]) == (2, 7, 1)
    assert stats["original_old"] == pytest.approx((3 / 7 + 2) / 2)
    assert stats["fixed_old"] == stats["refit_old"] == stats["original_old"]
    alt = report.pooled(folds, common=False)
    assert (alt["n"], alt["folds"], alt["complete"]) == (2, 8, 2)
    assert alt["fixed_old"] == pytest.approx((3 / 9 + 2) / 2)
    assert "refit_old" not in alt
    assert report.pooled(folds, common=True, indices=[3, 7])["switches"] == "3 7"


def test_replay_variation_does_not_count_a_shared_dose_as_two_distinct_states():
    import numpy as np

    report = import_module(PACKAGE + "replication_report")
    left = dict(a=1, weight=1.0)
    right = dict(a=2, weight=0.0)
    assert np.array_equal(report.weights(left), report.weights(right))
    assert report.weights(dict(a=0, weight=0.25)).tolist() == [0.75, 0.25, 0, 0, 0]


def test_replay_cannot_accept_missing_files_or_wrong_restored_state(tmp_path, monkeypatch):
    import json

    r = import_module(PACKAGE + "replicate")
    plan = r.inventory("ouro")
    pair = SimpleNamespace(model="ouro", tasks=("a", "b"))
    meta = {"directions": 0}
    codes = {k: f"{i:064x}" for i, k in enumerate(plan)}
    for k in ("zero", "raw"):
        codes["repeat-" + k] = codes[k]
    proof = dict(
        engine="d" * 32,
        order=list(plan),
        projections=codes,
        version="1",
        configuration={},
        physical_gpu=0,
        torch=str(r.torch.__version__),
        device="GPU",
    )
    monkeypatch.setattr(r, "version", lambda *a: "1")
    monkeypatch.setattr(r, "identity", lambda pair, key: meta)
    monkeypatch.setattr(r, "configuration", lambda p: {})
    monkeypatch.setattr(r.ev, "directory", lambda p: tmp_path)
    (tmp_path / "proof").mkdir()
    (tmp_path / "proof" / "engine.json").write_text(json.dumps(proof))
    for tag, spec in plan.items():
        data = dict(
            identity=r.ev.marker(meta, tag),
            spec=spec,
            factors=codes[tag],
            tasks={"a": {}, "b": {}},
            version="1",
            seconds=1,
        )
        (tmp_path / f"{tag}.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        r.completed(pair, tmp_path)
    (tmp_path / "predictions").mkdir()
    for tag in plan:
        path = tmp_path / f"{tag}.json"
        rows = path.with_suffix(".npz")
        text = tmp_path / "predictions" / path.name
        rows.write_bytes(b"row")
        text.write_text("{}")
        data = json.loads(path.read_text()) | dict(predictions=r.inp.sha(text), rows=r.inp.sha(rows))
        path.write_text(json.dumps(data))
    assert r.completed(pair, tmp_path) == proof
    target = tmp_path / "repeat-raw.json"
    target.write_text(json.dumps(json.loads(target.read_text()) | dict(factors="9" * 64)))
    with pytest.raises(ValueError):
        r.completed(pair, tmp_path)


def test_tracking_only_adds_validated_repeats_and_ouro_replays():
    t = import_module(PACKAGE + "tracking")
    initial = [
        dict(i=1, side=side, name=k, text=2, finish=0, changed=1)
        for side in ("old", "new")
        for k in ("zero", "raw")
    ]
    orig = t.stability_values(1, initial)
    assert orig == {"grid_repeat/text": 8, "grid_repeat/finish": 0, "grid_repeat/changed": 4}
    with pytest.raises(ValueError):
        t.stability_values(1, initial[1:])
    rows = [dict(i=1, label=k, alpha=1.0, old=3, new=1.0) for k in t.design.HEAD]
    plan = import_module(PACKAGE + "replicate").inventory("ouro")
    changes = []
    for key in plan:
        kind = "repeat" if key.startswith("repeat-") else "score_grid" if "@" in key else "generation"
        for side in ("old", "new"):
            changes.append(
                dict(i=1, kind=kind, label=key.removeprefix("repeat-"), side=side, changed=1, shift="-1.5")
            )
    proof = dict(switches=[dict(i=1, weights=165)])
    more = t.stability_values(1, initial, (proof, rows, changes))
    assert len(more) == 25 and more["replay/shift_max_pp"] == 1.5
    assert more["replay/within_changed"] == 4 and more["replay/between_changed"] == 330
    assert more["replay_old/joint"] == 3
    with pytest.raises(ValueError):
        t.stability_values(1, initial, (proof, rows, changes[1:]))
    with pytest.raises(ValueError):
        t.stability_values(1, initial, (proof, rows[:-1], changes))
    with pytest.raises(ValueError):
        t.stability_values(1, initial, (proof, rows, [changes[1]] + changes[1:]))


def test_replay_numeric_packet_resets_every_dose_without_changing_the_original(tmp_path):
    import numpy as np

    r = import_module(PACKAGE + "replication_report")
    group = "ouro-crg"
    digest = "f" * 64
    grid = dict(manifest=digest, repeats=[])
    n = 9
    base = {key: np.zeros(n) for key in r.KEYS}
    c = SimpleNamespace(i=1, k=2, tasks=["a", "b"], before=base, after=base)
    panel = dict(audit=dict(manifest=digest, completions=2 * n * 44))
    codes = {k: f"{i:064x}" for i, k in enumerate(r.KEYS)}
    for k in ("zero", "raw"):
        codes["repeat-" + k] = codes[k]
    proof = dict(
        order=list(r.KEYS),
        engine="a" * 32,
        projections=codes,
        physical_gpu=3,
        device="GPU",
        version="1",
        configuration={},
    )
    marker = dict(
        i=1,
        tasks=c.tasks,
        proof=proof,
        identity=dict(session=proof["engine"]),
        unique=165,
        receipt=digest,
    )
    doc = dict(group=group, source=digest, grid=digest, cells=[marker], completions=2 * n * 167, changes=[])
    arrays = {}
    for side, task in zip(r.SIDES, c.tasks, strict=True):
        for tag in r.KEYS:
            label = tag.removeprefix("repeat-")
            flip = tag == "joint@25" and side == "old"
            arr = np.zeros(n)
            if flip:
                arr[0] = 1
            arrays[f"1/{tag}/{side}"] = arr
            source = "repeat" if tag in r.REPEATS else "score_grid" if "@" in tag else "generation"
            row = dict(
                i=1,
                kind=source,
                label=label,
                side=side,
                task=task,
                count=n,
                text=int(flip),
                finish=0,
                changed=int(flip),
                shift=100 * float(arr.mean()),
                max=float(arr.max()),
                avg=float(arr.mean()),
            )
            doc["changes"].append(row)
            if tag in ("zero", "raw"):
                doc["changes"].append(row | dict(kind="grid_repeat"))
                grid["repeats"].append(row | dict(name=tag))
    path = tmp_path / group / "replication.npz"
    path.with_suffix(".sha256").parent.mkdir()
    path.with_suffix(".sha256").write_text(r.facts.pack(path, doc, arrays))
    cells, _, _ = r.attach(group, panel, grid, [c], tmp_path)
    assert cells[0].before["joint@25"][0] == 1
    assert c.before["joint@25"][0] == cells[0].after["joint@25"][0] == 0
    arrays["1/joint@25/old"][0] = 0
    path.with_suffix(".sha256").write_text(r.facts.pack(path, doc, arrays))
    with pytest.raises(ValueError):
        r.attach(group, panel, grid, [c], tmp_path)


def test_replay_table_audit_rejects_changed_files_and_support(tmp_path):
    import hashlib

    r = import_module(PACKAGE + "replication_report")
    path = tmp_path / "small.csv"
    path.write_text("count\n1\n")
    doc = dict(tables=dict(small=1), sha256=dict(small=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert r.load_tables(tmp_path, doc) == {"small": [dict(count="1")]}
    path.write_text("count\n2\n")
    with pytest.raises(ValueError):
        r.load_tables(tmp_path, doc)
    good = dict(n="2", folds="6", complete="1", mode="heldout", switches="1 4", tv="0.8", refit_old="32")
    r.check_support(good, 7)
    for error in (
        dict(switches="4 4"),
        dict(switches="1 8"),
        dict(tv="-1"),
        dict(complete="2"),
        dict(mode="whole"),
        dict(refit_old="9999"),
        dict(folds="9"),
    ):
        with pytest.raises(ValueError):
            r.check_support(good | error, 7)


def test_glue_endpoint_scores_through_an_identical_transfer_generation():
    r = import_module(PACKAGE + "replication_report")
    changes, checks = [], []
    labels = {"zero": "zero", "raw": "without-fisher.natural"}
    left = dict(i=1, engine="first", zero="0"*64, raw="1"*64)
    right = dict(engine="second", projections={k: left[a] for a, k in labels.items()})
    for key, label in labels.items():
        for side in ["old", "new"]:
            base = dict(i="1", task=side+"task", side=side, count="4")
            changes.append(dict(**base, kind="generation", label=key, text="2", changed="1", finish="0"))
            checks.append(dict(**base, mode="between", label=label, text="0", changed="0", finish="0"))
    assert r.cross_session([left], [right], changes, checks) == (2, 16, 8, 4)
    with pytest.raises(ValueError):
        r.cross_session([left], [right], changes[:-1], checks)
    checks[0]["text"] = "1"
    assert r.cross_session([left], [right], changes, checks) is None
    checks[0]["text"] = "0"
    right["projections"]["zero"] = "2"*64
    with pytest.raises(ValueError):
        r.cross_session([left], [right], changes, checks)

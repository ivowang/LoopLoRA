"""核对开发题身份、输入范围与已发布的历史结果。"""

import pytest


def response(key, **fields):
    return dict({"id": key, "correct": False, "format_valid": True, "finish_reason": "stop"}, **fields)


def test_order_and_uniqueness_are_both_required():
    from experiments.exposure_dynamics.source import decisions, digest

    rows = [response("a", correct=True), response("b")]
    ids = digest(["a", "b"])
    assert decisions(rows, ids, size=2) == [(1, 0, 0), (0, 0, 0)]
    with pytest.raises(ValueError, match="题目"):
        decisions(rows[::-1], ids, size=2)
    with pytest.raises(ValueError, match="题目"):
        decisions(rows[:1] * 2, digest(["a", "a"]), size=2)


@pytest.mark.parametrize(
    "patch",
    [
        {"correct": 1},
        {"correct": True, "format_valid": False},
        {"finish_reason": "other"},
    ],
)
def test_rejects_broken_verdicts(patch):
    from experiments.exposure_dynamics.source import decisions, digest

    with pytest.raises(ValueError, match="判定"):
        decisions([response("a", **patch)], digest(["a"]), size=1)


@pytest.fixture(scope="module")
def archive():
    from experiments.exposure_dynamics.source import frequencies

    return frequencies()


def test_real_data_have_only_anonymous_frequency_cells(archive):
    from experiments.exposure_dynamics.report import read_tables
    from experiments.exposure_dynamics.schema import DOC

    assert read_tables(DOC / "tables") == archive
    assert set(archive) == {"joint", "windows", "paths"}
    for name, expected in {"joint": 9 * 10, "windows": 2 * 9 * 10, "paths": 2 * 5 * 10}.items():
        rows = archive[name]
        assert sum(r["count"] for r in rows) == expected * 256
        assert all(r["count"] > 0 for r in rows)
        assert not set(rows[0]) & {"id", "prediction", "token_ids", "prompt", "answer"}
    for row in archive["joint"]:
        if row["task"] == "ab":
            for method in ("plain", "inflora"):
                assert row[method + "_immediate"] == row[method + "_final"]


def test_real_data_split_published_mixed_advantage(archive):
    for budget, expected in [(4000, (131, 280)), (256000, (673, 116))]:
        selected = [
            r
            for r in archive["joint"]
            if r["budget"] == budget and r["task"] != "ab" and r["mixed"] and not r["plain_final"]
        ]
        assert (
            tuple(sum(r["count"] for r in selected if r["plain_immediate"] == i) for i in (1, 0)) == expected
        )


def select(table, **labels):
    (match,) = [r for r in table if all(r[k] == v for k, v in labels.items())]
    return match


def test_reproduces_historical_counts_and_all_scopes(archive):
    from experiments.exposure_dynamics.report import reports

    tables = reports(archive)
    assert len(tables["endpoints"]) == 2 * 9 * 12
    assert len(tables["matched"]) == (2 * 9 + 9) * 12
    assert len(tables["timing"]) == 2 * 5 * 12
    assert len(tables["stages"]) == 2 * 5 * (45 + 9)
    for task, rows in (("first9", 2304), ("all10", 2560)):
        x = select(tables["endpoints"], method="plain", budget=256000, task=task)
        assert (x["rows"], x["lost"], x["gained"]) == (rows, 770, 32)
        assert x["lost_invalid"] == 83 and x["lost_length"] == 55
    pair = select(
        tables["matched"],
        left_method="plain",
        right_method="plain",
        left_budget=16000,
        right_budget=256000,
        task="first9",
    )
    assert (pair["shared"], pair["shared_left_lost"], pair["shared_right_lost"]) == (832, 494, 531)
    assert (pair["shared_delta"], pair["turnover_delta"], pair["lost_delta"]) == (37, 185, 222)
    arms = select(
        tables["matched"],
        left_method="plain",
        right_method="inflora",
        left_budget=256000,
        right_budget=256000,
        task="first9",
    )
    assert (arms["shared"], arms["shared_left_lost"], arms["shared_right_lost"]) == (1012, 667, 12)
    assert arms["shared_low"] < arms["shared_delta_pp"] < arms["shared_high"] < 0


def test_mismatched_windows_are_rejected_even_with_valid_cell_totals(archive):
    from experiments.exposure_dynamics.report import reports

    rows = list(archive["windows"])
    rows[0] = dict(rows[0], left_immediate=1 - rows[0]["left_immediate"])
    with pytest.raises(ValueError, match="联合频数|边际"):
        reports(dict(archive, windows=rows))


def test_missing_and_duplicated_frequency_cells_are_rejected(archive):
    from experiments.exposure_dynamics.report import reports

    for rows in [archive["joint"][1:], archive["joint"] + archive["joint"][:1]]:
        with pytest.raises(ValueError, match="联合频数"):
            reports(dict(archive, joint=rows))


def test_path_interior_is_checked_against_independent_stage_scores(archive):
    from experiments.exposure_dynamics.report import reports

    rows = list(archive["paths"])
    path = rows[0]["path"]
    rows[0] = dict(rows[0], path=path[:1] + str(1 - int(path[1])) + path[2:])
    with pytest.raises(ValueError, match="联合频数|阶段"):
        reports(dict(archive, paths=rows))


def test_public_round_trip_and_stale_files(archive, tmp_path):
    from experiments.exposure_dynamics.report import read_tables, emit

    emit(tmp_path, archive)
    loaded = read_tables(tmp_path)
    assert loaded == archive
    emit(tmp_path, loaded, check=True)
    (tmp_path / "joint.csv").write_text("不完整\n")
    with pytest.raises(ValueError, match="joint.csv"):
        emit(tmp_path, archive, check=True)


def test_joint_flags_and_temporarily_correct_mixed_only_are_recoverable(archive):
    from experiments.exposure_dynamics.report import reports

    tables = reports(archive)
    row = select(
        tables["matched"],
        left_method="plain",
        right_method="plain",
        left_budget=128000,
        right_budget=256000,
        task="first9",
    )
    assert (row["shared_unflagged"], row["unflagged_left_only"], row["unflagged_right_only"]) == (889, 34, 65)
    assert (row["unflagged_delta"], row["flagged_delta"]) == (31, 30)
    for r in tables["matched"]:
        assert r["unflagged_delta"] + r["flagged_delta"] == r["shared_delta"]
    for r in tables["timing"]:
        total = select(tables["endpoints"], method=r["method"], budget=r["budget"], task=r["task"])
        assert r["mixed_only_never"] + r["mixed_only_transient"] == total["mixed_only_i0"]
        assert r["mixed_only_never"] <= r["never_correct"]
        assert r["mixed_only_transient"] <= r["transient_only"]


def test_stage_paths_bind_mixed_even_when_serial_was_immediately_correct(archive):
    from experiments.exposure_dynamics.report import reports

    rows = list(archive["paths"])
    keys = {(r["method"], r["budget"], r["task"], r["mixed"], r["path"]) for r in rows}
    j = next(
        i
        for i, r in enumerate(rows)
        if r["path"][0] == "1"
        and (r["method"], r["budget"], r["task"], 1 - r["mixed"], r["path"]) not in keys
    )
    rows[j] = dict(rows[j], mixed=1 - rows[j]["mixed"])
    with pytest.raises(ValueError, match="阶段路径边际"):
        reports(dict(archive, paths=rows))


def test_serial_rejects_evidence_for_the_wrong_task():
    import json
    from zipfile import ZipFile

    from experiments.exposure_dynamics.source import BASE, serial

    item = json.loads((BASE / "plain/evidence/1000.json").read_text())["stages"][0]["scores"][0]
    with ZipFile(BASE / "plain/records/1000.zip") as z:
        with pytest.raises(ValueError, match="串行记录"):
            serial(z, "sequential_lora", 1000, 1, item["task"], item["ids"], dict(item, task="ab"))


def test_omitting_one_task_recomputes_each_denominator(archive):
    from experiments.exposure_dynamics.report import reports

    tables = reports(archive)
    rows = tables["omissions"]
    assert len(rows) == (18 + 27) * 9
    assert all(r["rows"] == 2048 and r["omitted"] != "ab" for r in rows)
    x = select(
        rows,
        left_method="mixed",
        right_method="plain",
        left_budget=4000,
        right_budget=4000,
        omitted="binary_matrix",
    )
    assert (x["mixed_only_i1"], x["mixed_only"]) == (109, 268)
    assert x["mixed_only_i1_pct"] == pytest.approx(100 * 109 / 268)
    assert x["final_minus_mixed_pp"] == pytest.approx(-100 * 206 / 2048)
    y = select(
        rows,
        left_method="plain",
        right_method="plain",
        left_budget=16000,
        right_budget=256000,
        omitted="isomorphic_strings",
    )
    assert (y["shared_delta"], y["shared"], y["turnover_delta"]) == (-18, 636, 180)
    assert y["shared_delta_pp"] == pytest.approx(-100 * 18 / 636)
    inf = [r for r in rows if r["left_method"] == "plain" and r["right_method"] == "inflora"]
    assert len(inf) == 81 and all(r["shared_delta_pp"] < 0 for r in inf)

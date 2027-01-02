"""End-to-end tests including offline, anonymous-only reconstruction."""

import csv

import pytest


def test_partial_run_rejects_stale_full_outputs(archive, tmp_path):
    from experiments.feedback_signal.__main__ import main

    common = ["--output", str(tmp_path), "--no-plots"]
    main(["extract", *common])
    for flags in ([], ["--check"]):
        with pytest.raises(ValueError, match="different scope"):
            main(["extract", "--main-seed", "211", *common, *flags])
    main(["extract", *common, "--check"])


def test_partial_cli_and_no_private_output(archive, tmp_path, monkeypatch):
    from experiments.feedback_signal.__main__ import main

    args = ["extract", "--main-seed", "401", "--output", str(tmp_path), "--no-plots"]
    main(args)
    main(args + ["--check"])
    assert len(list(tmp_path.rglob("*.csv"))) == 7
    assert not (tmp_path / "tables/positions.csv").exists()
    for path in tmp_path.rglob("*.csv"):
        text = path.read_text()
        assert all(
            key not in text for key in ("uid", "private-", "in-memory", "/", "adapter", "session")
        )
        assert "\r" not in path.read_bytes().decode()
    with (tmp_path / "tables/schedules.csv").open() as f:
        assert {row["sft_tokens"] for row in csv.DictReader(f)} == {""}
    main(args + ["--with-sft"])
    with (tmp_path / "tables/schedules.csv").open() as f:
        assert all(int(row["sft_tokens"]) > 0 for row in csv.DictReader(f))
    monkeypatch.delenv("OS_ROOT")
    main(["rebuild", "--input", str(tmp_path), "--no-plots", "--check"])


def test_rebuild_from_three_public_sources_is_identical(archive, tmp_path, monkeypatch):
    from experiments.feedback_signal.__main__ import main

    original = tmp_path / "extract"
    copy = tmp_path / "offline"
    main(["extract", "--output", str(original), "--no-plots"])
    assert len(list(original.rglob("*.csv"))) == 8
    monkeypatch.delenv("OS_ROOT")
    for file in (original / "counts").glob("*.csv"):
        dest = copy / "counts" / file.name
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(file.read_bytes())
    args = ["rebuild", "--input", str(copy), "--no-plots"]
    main(args)
    main([*args, "--output", str(original), "--check"])
    for file in original.rglob("*.csv"):
        assert file.read_bytes() == (copy / file.relative_to(original)).read_bytes()
    stale = copy / "tables/pairs.csv"
    stale.write_text("stale\n")
    with pytest.raises(ValueError, match="pairs.csv"):
        main([*args, "--check"])
    assert stale.read_text() == "stale\n"


def test_rebuild_fails_before_writing_on_extra_public_field(archive, tmp_path):
    from experiments.feedback_signal.__main__ import main

    main(["extract", "--main-seed", "211", "--output", str(tmp_path), "--no-plots"])
    data = tmp_path / "counts/paired.csv"
    data.write_text(data.read_text().replace("left,", "left,private,", 1))
    dest = tmp_path / "bad"
    with pytest.raises(ValueError):
        main(["rebuild", "--input", str(tmp_path), "--output", str(dest), "--no-plots"])
    assert not dest.exists()

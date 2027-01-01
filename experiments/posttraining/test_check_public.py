from pathlib import Path

import pytest

from .check_public import DIAGNOSTICS, prepare, compare


def test_public_csv_writer_needs_no_service_or_handoff(tmp_path):
    from .formatting import write_csv

    dst = tmp_path / "tables/check.csv"
    write_csv(dst, [dict(start="right", share=1 / 3), dict(start="wrong", diff=5)])
    assert dst.read_bytes() == b"start,share,diff\nright,0.33333333,\nwrong,,5\n"


def test_only_public_inputs_and_study_intros_are_copied(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "tables").mkdir(parents=True)
    (src / "tables/input.csv").write_text("count\n17\n")
    (src / "tables/mmlu-origins.csv").write_text("output")
    (src / "stages.md").write_text("output")
    for stem in DIAGNOSTICS:
        (src / (stem + ".md")).write_text("intro\n\n## 数值结果\n\noutput\n")
    prepare(src, dst)
    assert (dst / "tables/input.csv").read_text() == "count\n17\n"
    assert not (dst / "stages.md").exists()
    assert not (dst / "tables/mmlu-origins.csv").exists()
    for stem in DIAGNOSTICS:
        assert (dst / (stem + ".md")).read_text().strip() == "intro"
    (src / (DIAGNOSTICS[0] + ".md")).write_text("intro\n")
    with pytest.raises(ValueError):
        prepare(src, tmp_path / "other")


def test_detect_missing_changed_extra_and_allow_font_differences(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    for d in (src, dst):
        (d / "figures").mkdir(parents=True)
        (d / "answer.md").write_text("answer")
        (d / "figures/p.png").write_bytes(b"png1")
    files = {Path("answer.md")}
    assert compare(src, dst, files, True) == (1, 1, [])
    (dst / "figures/p.png").write_bytes(b"png2")
    assert compare(src, dst, files, False) == (1, 1, ["p.png"])
    with pytest.raises(ValueError):
        compare(src, dst, files, True)
    (dst / "answer.md").write_text("other")
    with pytest.raises(ValueError):
        compare(src, dst, files, False)
    (dst / "answer.md").write_text("answer")
    (dst / "figures/p.png").unlink()
    with pytest.raises(ValueError):
        compare(src, dst, files, False)
    (dst / "figures/p.png").write_bytes(b"png1")
    (dst / "figures/unknown.png").write_bytes(b"png3")
    with pytest.raises(ValueError):
        compare(src, dst, files, False)

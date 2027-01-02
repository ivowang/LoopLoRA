"""不依赖归档回答重建公开表图。"""

import struct

import pytest


def test_public_rebuild_and_check(tmp_path):
    from experiments.exposure_dynamics.__main__ import main

    args = ["--output", str(tmp_path), "--no-plots"]
    main(args)
    assert len(list((tmp_path / "tables").glob("*.csv"))) == 8
    main([*args, "--check"])
    (tmp_path / "tables/endpoints.csv").write_text("缺失\n")
    with pytest.raises(ValueError, match="endpoints.csv"):
        main([*args, "--check"])


def test_plots_are_deterministic_and_stale_output_is_rejected(tmp_path):
    pytest.importorskip("matplotlib")
    from experiments.exposure_dynamics.figures import draw
    from experiments.exposure_dynamics.report import read_tables, reports
    from experiments.exposure_dynamics.schema import DOC

    data = reports(read_tables(DOC / "tables"))
    draw(tmp_path, data)
    files = sorted(tmp_path.glob("*.png"))
    assert len(files) == 3
    for file in files:
        width, height = struct.unpack(">II", file.read_bytes()[16:24])
        assert width >= 1600 and height >= 800
    draw(tmp_path, data, check=True)
    (tmp_path / "disagreements.png").write_bytes(b"")
    with pytest.raises(ValueError, match="disagreements.png"):
        draw(tmp_path, data, check=True)


def test_stage_totals_do_not_overlap_panel_titles():
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt
    from experiments.exposure_dynamics.figures import exits, style
    from experiments.exposure_dynamics.report import read_tables, reports
    from experiments.exposure_dynamics.schema import DOC

    with plt.rc_context(style()):
        fig = exits(reports(read_tables(DOC / "tables")))
        fig.canvas.draw()
        for ax in fig.axes:
            title = ax.title.get_window_extent()
            assert not any(title.overlaps(text.get_window_extent()) for text in ax.texts)
        plt.close(fig)

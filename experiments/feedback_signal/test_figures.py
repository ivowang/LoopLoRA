"""The offline plots must identify partial scope, fit their canvas and be reproducible."""

from itertools import combinations
import struct

import pytest

pytest.importorskip("matplotlib")


def test_public_png_roundtrip_and_changed_figure_rejected(baseline, tmp_path, monkeypatch):
    from experiments.feedback_signal.__main__ import main, publish

    monkeypatch.delenv("OS_ROOT", raising=False)
    publish(tmp_path, baseline, check=False, plots=True)
    files = sorted((tmp_path / "figures").glob("*.png"))
    assert {p.name for p in files} == {"reward-profile.png", "paired-turnover.png"}
    for file in files:
        width, height = struct.unpack(">II", file.read_bytes()[16:24])
        assert width >= 1800 and height >= 900
    args = ["rebuild", "--input", str(tmp_path), "--check"]
    main(args)
    files[0].write_bytes(b"")
    with pytest.raises(ValueError, match=files[0].name):
        main(args)


@pytest.mark.parametrize("partial", [True, False])
def test_scope_labels_and_text_fit(archive, baseline, partial):
    from experiments.feedback_signal.figures import paired_turnover, plt, reward_profile, style
    from experiments.feedback_signal.report import reports
    from experiments.feedback_signal.source import extract

    data = reports(extract(main_seed=307) if partial else baseline)
    with plt.rc_context(style()):
        for plot in (reward_profile, paired_turnover):
            fig = plot(data)
            fig.canvas.draw()
            texts = [*fig.texts, *(label for ax in fig.axes for label in ax.texts)]
            words = [t.get_text() for t in texts]
            assert any(("单种子 307" if partial else "3 个种子") in t for t in words)
            assert ("48 步" in words) == (not partial and plot is reward_profile)
            bounds = [t.get_window_extent() for t in texts]
            for rect in bounds:
                assert fig.bbox.x0 <= rect.x0 < rect.x1 <= fig.bbox.x1
                assert fig.bbox.y0 <= rect.y0 < rect.y1 <= fig.bbox.y1
            for i, j in combinations(range(len(bounds)), 2):
                assert not bounds[i].overlaps(bounds[j]), (words[i], words[j])
            plt.close(fig)


def test_extreme_rare_rates_are_not_displayed_as_zero_or_one_hundred():
    from experiments.feedback_signal.figures import pct_text

    assert pct_text(0) == "0.0"
    assert pct_text(100) == "100.0"
    assert pct_text(100 / 2304) == "<0.1"
    assert pct_text(100 - 100 / 2304) == ">99.9"

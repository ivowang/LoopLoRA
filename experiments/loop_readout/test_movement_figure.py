import pytest

pytest.importorskip("matplotlib")
from .movement_figure import loss_table, render
from .corrections import CLASSES


def test_common_and_one_sided_events():
    panel = [
        dict(
            subset=k,
            n=100,
            both=48,
            neither=22,
            seq_only=10,
            mix_only=20,
            seq=58,
            mix=68,
        )
        for k in CLASSES
    ]
    panel[1] = dict(panel[1], n=40)
    panel[2] = dict(panel[2], n=60)
    d = loss_table(panel)
    assert d.tolist() == [[42, 42], [32, 32]]
    assert render("pilot", "MCI", [panel, panel]).startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        loss_table(panel[:3])

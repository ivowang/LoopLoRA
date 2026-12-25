"""Sign and source checks for the robustness and branch-removal panels."""
import pytest
from experiments.shared_loop import diagnostic_figures as f


def test_matrix_plot_uses_paired_acquisition_denominators():
    rows = [dict(model="ouro", task="rotate_matrix", method=a, stage=s, cohort="common",
                 n=37, correct=37, copy_error=0, invalid=0, other_error=0, pass_pct=100)
            for a in ("inflora", "lag-inflora") for s in (10, 8, 9)]
    lhs, rhs = f.trajectory(rows, "ouro", "rotate_matrix", 8)
    assert [r["stage"] for r in lhs] == [8, 9, 10]
    assert len(rhs) == 3 and rhs[2]["n"] == 37
    for broken in (rows[:-1], rows + rows[:1], [rows[0] | {"copy_error":1}] + rows[1:],
                   [rows[0] | {"n":38, "correct":38}] + rows[1:]):
        with pytest.raises(ValueError):
            f.trajectory(broken, "ouro", "rotate_matrix", 8)


def test_last_read_is_a_subcase_of_the_shared_module():
    rows = []
    for m, b in f.SETTINGS:
        for a in f.ARMS:
            for key in f.REMOVALS:
                if a == "lag" and key != "no_previous":
                    continue
                n = 8 if b == "trace" else 10
                rows.append(dict(model=m,bench=b,arm=a,removal=key,full=58,removed=56,loss=2,lower=-1,upper=6,
                                 old=1,last=n+1))
    grid = f.removals(rows)
    assert grid["inkling","crg","lag","no_previous"] == (2.,-1.,6.)
    assert ("inkling","crg","lag","no_host") not in grid
    for wrong in (rows[1:], rows+[rows[0]], rows[:-1]+[rows[-1] | {"removed":55}],
                  rows[:-1]+[rows[-1] | {"last":8}]):
        with pytest.raises(ValueError):
            f.removals(wrong)


def test_official_and_rescored_effects_reconcile_and_share_comparison():
    rows = f.whitespace(f.read_csv("whitespace-pairs.csv"))
    pair = ("inkling","lag","lora","F")
    assert rows[pair + ("strict",)][0] == pytest.approx(33.2186,abs=1e-4)
    assert rows[pair + ("trimmed",)][0] == pytest.approx(2.20833,abs=1e-4)
    assert rows[pair + ("strict_minus_trimmed",)][0] == pytest.approx(31.010,abs=1e-3)
    records = f.read_csv("whitespace-pairs.csv")
    records[0]["delta"] = "33"
    with pytest.raises(ValueError):
        f.whitespace(records)

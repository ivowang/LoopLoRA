from copy import deepcopy

import pytest

from experiments.shared_loop import paper_figures as figures
from experiments.shared_loop import result_view as view


def fixture():
    A = [[90, 0, 11], [80, 75, 34], [60, 60, 75]]
    B = [[80, 3, 15], [80, 85, 27], [50, 50, 80]]
    pairs = {}
    for a,b in view.pairs():
        pairs[f"{a}/{b}"] = {}
        for k in view.KEYS:
            d = view.measures(A)[k]-view.measures(B)[k]
            pairs[f"{a}/{b}"][k] = [d,d-4,d+2]
    sample = dict(tasks=["A","B","C"],matrices={a:A if a in view.HOST else B for a in view.LABELS},paired=pairs)
    body = {"results":{"ouro-trace":sample}}
    directions = [dict(model="ouro",benchmark="trace",method=arm,stage=i+2,task=t,old_ratio=str(v))
                  for arm in figures.SD for i,(t,v) in enumerate([("B",.73),("C",1.2)])]
    return body,directions


def test_paired_intervals_reverse_endpoints_when_reporting_reduction_in_forgetting():
    bundle,_ = fixture()
    pair="lag-sd-lora/sd-lora"
    one=bundle["results"]["ouro-trace"]
    assert figures.interval(one,pair,"L") == pytest.approx((10,8,14))
    assert figures.interval(one,pair,"F") == pytest.approx((5,1,7))
    assert figures.interval(one,pair,"I") == pytest.approx((-5/3,-5/3-4,-5/3+2))


def test_sd_old_scores_match_each_actual_switch_and_historical_norm_ratio():
    values,directions = fixture()
    shifts = figures.sd_data(values,directions)["ouro-trace"]
    assert shifts["lag-sd-lora"] == [(-10.,.73),(-17.5,1.2)]
    assert shifts["sd-lora"] == [(0.,.73),(-32.5,1.2)]
    bad = deepcopy(directions)
    bad[-1]["task"]="wrong"
    for rows in (bad, directions[1:], directions+directions[:1]):
        with pytest.raises(ValueError):
            figures.sd_data(values,rows)


def test_zero_norm_is_a_value_and_undefined_norm_is_not_imputed():
    values, directions = fixture()
    for row in directions:
        row["old_ratio"] = "0.0" if row["stage"] == 2 else ""
    pairs = figures.sd_data(values,directions)["ouro-trace"]["sd-lora"]
    assert pairs == [(0.,0.),(-32.5,None)]
    directions[0]["old_ratio"] = "-1"
    with pytest.raises(ValueError):
        figures.sd_data(values,directions)


def test_all_effects_match_registered_pairs_and_all_level_rows_are_unique():
    assert len(figures.BY_METHOD)==len(set(figures.BY_METHOD))==len(view.LABELS)
    assert set(figures.BY_METHOD)==set(view.LABELS)==set(figures.NAMES)
    assert {tuple(k.split("/")) for k in figures.CONTRASTS} <= set(view.pairs())
    assert {"lag-sd-lora/protect-sd-lora", "protect-sd-lora/sd-lora",
            "lag-inflora/inflora", "lag-lora/lora","lag/lora","lag-sd-lora/sd-lora"} <= set(figures.CONTRASTS)


@pytest.mark.parametrize("low,high",[(-25,23),(.07,8),(-7.1,-1),(.8,.9),(0,0)])
def test_plot_limits_do_not_hide_the_extreme_points_or_no_change(low,high):
    lo,hi=figures.extent([low,high],anchor=0.)
    assert lo < min(low,0.) and hi > max(high,0.)
    lo,hi=figures.extent([low,high],anchor=1.)
    assert lo < min(low,1.) and hi > max(high,1.)

from copy import deepcopy

import pytest


def test_summary_decomposes_forgetting_and_last_task():
    from experiments.shared_loop.report import summarize, change
    tasks = ["A","B","C"]
    frozen = {t:{"score":.02, "count":10,"ids_sha256":t} for t in tasks}
    def prepare(cells):
        return {str(i):{t:{"score":v, "count":10,"ids_sha256":t} for t,v in zip(tasks,row,strict=True)}
                for i,row in enumerate(cells,1)}
    x = prepare([[.8,.35,.15],[.65,.7,.25],[.6,.5,.4]])
    y = prepare([[.65,.45,.15],[.65,.65,.25],[.2,.2,.8]])
    a = summarize(tasks,frozen,x)
    b = summarize(tasks,frozen,y)
    assert a["F"] == pytest.approx(50)
    assert a["L"] == pytest.approx(20)
    assert a["oldI"] == pytest.approx(75)
    assert a["oldF"] == pytest.approx(55)
    d = change(a,b,3)
    assert d["F"] == pytest.approx(10)
    assert d["I"] + d["retention"] == pytest.approx(10)
    assert d["oldF"] == pytest.approx(35)
    assert d["last"] == pytest.approx(-40)
    for key in ("I","F","L","last","oldF","oldI"):
        with pytest.raises(ValueError):
            change(a | {key:a[key]+1},b,3)
    with pytest.raises(ValueError):
        summarize(tasks,frozen,{"1":x["1"]})


def test_stage_updates_and_exposure_are_paired():
    from experiments.shared_loop.report import verify_journal
    rows = [dict(stage=1, update=i, optimizer_update=i, epoch=1, batch_tokens=100, target_tokens=100*i,
                 batch_loss=(2. if i==1 else 1.), loss=(2. if i==1 else 1.5), clipped=i-1,
                 penalty=.25, grad_norm=1., batch_sha256="b"*64)
            for i in (1,2)]
    stages = {"1": dict(updates=2,tokens=200,loss=1.5,clipped=1,penalty=.25,
                         epochs=[dict(epoch=1,tokens=200,loss=1.5)])}
    assert verify_journal(rows,stages)
    for key in ("stage","update","optimizer_update","batch_tokens","target_tokens","batch_loss","loss",
                "penalty","clipped","epoch"):
        data = deepcopy(rows)
        data[-1][key] += 1
        with pytest.raises(ValueError):
            verify_journal(data,stages)
    for bad in (rows[:1],rows+rows):
        with pytest.raises(ValueError):
            verify_journal(bad,stages)


def test_render_keeps_all_cells_and_baseline_separate():
    from experiments.shared_loop.report import render
    order = ["X","Y"]
    frozen = {t:{"score":.03} for t in order}
    matrix = {str(i):{t:{"score":.01*(j+i)} for j,t in enumerate(order)} for i in (1,2)}
    md = render(order,frozen,matrix,3)
    assert "**1.000**" in md and "**3.000**" in md
    assert md.count("2.000") == 2
    assert "冻结" in md and md.count("3.000") == 3


def test_normalized_weight_index_matches_all_twenty_archived_runs():
    from experiments.shared_loop.report import (MODELS, BENCHES, REFERENCES, original, weight_index)
    seen = 0
    for m in MODELS:
        for b in BENCHES:
            for arm in REFERENCES:
                data, run = original(m,b,arm)
                hashes = weight_index(run,len(data["order"]))
                assert set(hashes) == set(run["matrix"])
                for i, expected in hashes.items():
                    raw = run["artifacts"]["checkpoints"]
                    assert expected == (raw.get(i) or raw[f"stage-{i}.pt"])["sha256"]
                    seen += 1
    assert seen == 180

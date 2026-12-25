"""Regression tests for denominators and display gaps. Synthetic data never leave tests."""
from math import isnan

import pytest

from .protocol import GRID, TAGS, settings
from .report import controls, gather, planned, summarize


@pytest.mark.parametrize("tag",TAGS)
def test_task_count_denominators(tag):
    tasks = settings(tag)[2]
    rows = controls(tag)[128000,len(tasks),"lora"]
    left = [dict(v,score=5.) for v in rows]
    right = [dict(v,score=(20 if i==0 else 50 if i==1 else 80)) for i,v in enumerate(rows)]
    total,by_task = summarize(tag,128000,2,planned(tag)[128000,2],left,right)
    assert total["seen_inflora"]==35 and total["seen_delta_pp"]==30
    assert total["old_inflora"]==20 and total["new_inflora"]==50 and total["future_inflora"]==80
    assert sum(v["seen"] for v in by_task)==2 and total["all_inflora"]>total["seen_inflora"]
    first,_ = summarize(tag,128000,1,planned(tag)[128000,1],left,right)
    assert first["old_delta_pp"] is None and first["new_inflora"]==first["seen_inflora"]
    last,_ = summarize(tag,128000,len(tasks),planned(tag)[128000,len(tasks)],left,right)
    assert last["future_inflora"] is None and last["all_inflora"]==last["seen_inflora"]


@pytest.mark.parametrize("tag",TAGS)
def test_native_endpoint_keys(tag):
    expected,arms = gather(tag)
    t = len(settings(tag)[2])
    assert set((n,t,"lora") for n in GRID)<=set(arms)
    assert len(expected)==4+5*t


@pytest.mark.parametrize("tag",TAGS)
def test_missing_observations_are_gaps(tag):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from .figure import exposures,prefixes
    tasks = settings(tag)[2]
    t = len(tasks)
    modes = ("mixed","inflora")
    paired = {(n,k):{"seen_"+mode:v for mode in modes}
              for n,k,v in [(1000,t,10.),(4000,t,40.),(128000,1,10.),(128000,3,30.)]}
    scores = {(n,k,name):{mode:row["seen_"+mode] for mode in modes}
              for (n,k),row in paired.items() for name in tasks}
    for arms in [modes,modes[0:1]]:
        fig = exposures(tag,paired,scores,arms)
        for a in fig.axes:
            assert len(a.lines)==t+1
            for line in a.lines[1:]:
                assert list(line.get_xdata())==list(GRID)
                y = line.get_ydata()
                assert y[0]==10 and isnan(y[1]) and y[2]==40
        bounds = fig.legends[0].get_window_extent().transformed(fig.transFigure.inverted())
        assert .01<bounds.x0 and bounds.x1<.99 and bounds.y0>.045
        plt.close(fig)
    fig = prefixes(tag,paired)
    for line in fig.axes[0].lines:
        assert list(line.get_xdata())==list(range(1,t+1))
        assert isnan(line.get_ydata()[1]) and line.get_ydata()[2]==30.
    plt.close(fig)
    from .extra.schedule import EXTRA
    paired[4000,2] = {"seen_mixed":14.,"seen_inflora":21.}
    fig = prefixes(tag,paired,EXTRA)
    assert len(fig.axes)==3
    for i,(ax,n) in enumerate(zip(fig.axes,EXTRA,strict=True)):
        assert ax.texts[0].get_text()==f"{n//1000}k full sequence"
        assert ax.lines[0].get_markersize()>ax.lines[1].get_markersize()+2
        bounds = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        assert i/len(EXTRA)<bounds.x0<bounds.x1<(i+1)/len(EXTRA)
        for j,line in enumerate(ax.lines):
            assert line.get_gid()==modes[j]+"-"+str(n)
            y = line.get_ydata()
            if i==0:
                assert y[1]==(14.,21.)[j] and y[-1]==40. and isnan(y[2])
            else:
                assert all(map(isnan,y))
    plt.close(fig)


def test_matching_uses_a_single_run_for_both_stops():
    from experiments.ouro_crg_full_sft.common import sha
    from .report import check_trajectories, decoder
    from .protocol import DOC, HERE, read_csv
    tag = "inkling-trace"
    last = next(x for x in read_csv(DOC/"prefixes.csv") if x["tag"]==tag
                and x["budget"]=="256000" and x["k"]=="2")
    a = dict(budget=128000,k=2,method="lora",training="one",schedule=last["mixed_sha256"],
             trainer=sha(HERE/"train.py"),model="a",calibration=[],decoder=decoder())
    run = next(x for x in read_csv(DOC/"trials.csv") if x["tag"]==tag and x["prefix"]=="2")
    b = dict(a,budget=256000,model="b",microbatches=int(run["train_microbatches"]))
    check_trajectories(tag,[a,b])
    for field,value in (("training","other"),("k",1),("schedule",last["inflora_sha256"]),
                        ("microbatches",0),("decoder","old")):
        with pytest.raises(ValueError):
            check_trajectories(tag,[a,dict(b,**{field:value})])


def test_stale_files_and_cross_model_data(monkeypatch,tmp_path):
    from . import report,figure
    from .protocol import csv_file
    tag = "inkling-crg"
    dest = tmp_path/tag
    dest.mkdir()
    monkeypatch.setattr(figure,"REPORT",tmp_path)
    monkeypatch.setattr(report,"REPORT",tmp_path)
    wrong = [{"tag":"ouro-crg"}]
    for name in ("averages.csv","tasks.csv","serial.csv","serial.md"):
        csv_file(dest/name,wrong)
    monkeypatch.setattr(figure,"paired",lambda _:(None,None,[{"tag":tag}],[]))
    with pytest.raises(ValueError,match="Wrong suite"):
        figure.load(tag)
    (dest/"exposure.pdf").write_bytes(b"old")
    monkeypatch.setattr(report,"paired",lambda _:({},{},[],[]))
    report.generate(tag,False)
    assert {p.name for p in dest.iterdir()}=={"README.md"}


@pytest.mark.parametrize("tag",TAGS)
def test_a_serial_stage_without_a_control_is_only_in_the_serial_table(tag,monkeypatch,tmp_path):
    from . import report
    from .protocol import read_csv
    tasks = settings(tag)[2]
    t = len(tasks)
    expected = planned(tag)
    arms = controls(tag)
    for n,k,base in ((128000,1,10),(128000,3,20),(256000,1,30)):
        arms[n,k,"inflora"] = [dict(r,score=base+i) for i,r in enumerate(arms[n,t,"lora"])]
    monkeypatch.setattr(report,"gather",lambda _: (expected,arms))
    monkeypatch.setattr(report,"REPORT",tmp_path)
    info = report.generate(tag,False)
    assert info["inflora"]==3 and info["points"]==info["prefix"]==0
    dest = tmp_path/tag
    assert not (dest/"averages.csv").exists() and not (dest/"tasks.csv").exists()
    table = read_csv(dest/"serial.csv")
    assert [(r["budget"],r["k"],r["seen_mean"]) for r in table]==[
        ("128000","1","10.0"),("128000","3","21.0"),("256000","1","30.0")]
    assert int(table[1]["examples"])==expected[128000,3][0] and table[1]["last_task"]==tasks[2]
    assert float(table[1]["all_mean"])==20+(t-1)/2
    page = (dest/"serial.md").read_text()
    assert f"| {tasks[0]} | **10.00** | — | 20.00 |" in page
    assert f"| {tasks[2]} | *12.00* | — | **22.00** |" in page


def test_full_summary_and_shared_endpoints(monkeypatch,tmp_path):
    from . import report
    from .protocol import read_csv

    def sample(tag):
        t = len(settings(tag)[2])
        rows = controls(tag)[1000,t,"lora"]
        right = [dict(row,score=5 if i==0 else 15) for i,row in enumerate(rows)]
        left = [dict(row,score=50) for row in rows]
        expected = planned(tag)
        arms = {(n,k,a):side for (n,k) in expected for a,side in (("inflora",right),("lora",left))}
        return expected,arms

    monkeypatch.setattr(report,"gather",sample)
    monkeypatch.setattr(report,"REPORT",tmp_path)
    totals = report.run(final=True)
    assert [sum(c[key] for c in totals) for key in ("points","exposure","prefix","inflora","new_mixed")]==[
        196,36,180,196,160]
    table = read_csv(tmp_path/"means.csv")
    assert len({(r["tag"],r["budget"],r["k"]) for r in table})==len(table)==196
    assert sum(len(read_csv(tmp_path/t/"tasks.csv")) for t in TAGS)==1784
    stages = [r for tag in TAGS for r in read_csv(tmp_path/tag/"serial.csv")]
    matched = {(r["tag"],r["budget"],r["k"]):r for r in table}
    assert len(stages)==180
    crg = (tmp_path/"ouro-crg"/"README.md").read_text()
    assert "| 2 | binary_alternation |"+" −40.00 |"*5 in crg
    assert crg.index("prefix-extra.png")<crg.index("### 完整序列 4k")
    for r in stages:
        pair = matched[r["tag"],r["budget"],r["k"]]
        assert pair["seen_inflora"]==r["seen_mean"] and pair["all_inflora"]==r["all_mean"]
    page = (tmp_path/"README.md").read_text()
    assert "| Ouro × CRG | 128k | 2 | 25,600 | 50.00 | 10.00 | −40.00 |" in page
    assert "| Inkling × TRACE | 256k | 50.00 | 13.75 | −36.25 |" in page

"""Regression tests for denominators and display gaps. Synthetic data never leave tests."""
from math import isnan

import pytest

from .protocol import GRID, TAGS, settings
from .report import controls, gather, planned, summarize
from .scope import TRACK, budgets, count


@pytest.mark.parametrize("tag",TAGS)
def test_task_count_denominators(tag):
    tasks = settings(tag)[2]
    rows = controls(tag)[128000,len(tasks),"lora"]
    left = [dict(v,score=5.) for v in rows]
    right = [dict(v,score=(20 if i==0 else 50 if i==1 else 80)) for i,v in enumerate(rows)]
    total,by_task = summarize(tag,128000,2,(2000,125,9000),left,right)
    assert total["seen_inflora"]==35 and total["seen_delta_pp"]==30
    assert total["old_inflora"]==20 and total["new_inflora"]==50 and total["future_inflora"]==80
    assert sum(v["seen"] for v in by_task)==2 and total["all_inflora"]>total["seen_inflora"]
    first,_ = summarize(tag,128000,1,(1000,63,4500),left,right)
    assert first["old_delta_pp"] is None and first["new_inflora"]==first["seen_inflora"]
    last,_ = summarize(tag,128000,len(tasks),planned(tag)[128000,len(tasks)],left,right)
    assert last["future_inflora"] is None and last["all_inflora"]==last["seen_inflora"]


@pytest.mark.parametrize("tag",TAGS)
def test_native_endpoint_keys(tag):
    expected,arms = gather(tag)
    t = len(settings(tag)[2])
    assert set((n,t,"lora") for n in GRID)<=set(arms)
    assert len(expected)==count(tag)==(54 if tag==TRACK else 9)
    assert all((n,k) in expected for n,k,arm in arms if not arm.endswith("_immediate"))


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
    dest = tmp_path/"tables"/tag
    dest.mkdir(parents=True)
    monkeypatch.setattr(figure,"REPORT",tmp_path)
    monkeypatch.setattr(report,"REPORT",tmp_path)
    wrong = [{"tag":"ouro-crg"}]
    for name in ("averages.csv","tasks.csv","serial.csv","immediate.csv"):
        csv_file(dest/name,wrong)
    monkeypatch.setattr(figure,"paired",lambda _:(None,None,[{"tag":tag}],[]))
    with pytest.raises(ValueError,match="Wrong suite"):
        figure.load(tag)
    chart = tmp_path/"figures"/tag/"exposure.pdf"
    chart.parent.mkdir(parents=True)
    chart.write_bytes(b"old")
    grid = chart.with_name("tasks-inflora.svg")
    grid.write_bytes(b"old")
    page = tmp_path/"exposure"/tag
    page.mkdir(parents=True)
    (page/"immediate.md").write_bytes(b"old")
    monkeypatch.setattr(report,"paired",lambda _:({},{},[],[]))
    report.generate(tag,False)
    assert not any(dest.iterdir()) and not chart.exists() and not grid.exists()
    assert {p.name for p in page.iterdir()}=={"README.md"}


def test_a_serial_stage_without_a_control_is_only_in_the_serial_table(monkeypatch,tmp_path):
    tag = TRACK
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
    dest = tmp_path/"tables"/tag
    assert not (dest/"averages.csv").exists() and not (dest/"tasks.csv").exists()
    table = read_csv(dest/"serial.csv")
    assert [(r["budget"],r["k"],r["seen_mean"]) for r in table]==[
        ("128000","1","10.0"),("128000","3","21.0"),("256000","1","30.0")]
    assert int(table[1]["examples"])==expected[128000,3][0] and table[1]["last_task"]==tasks[2]
    assert float(table[1]["all_mean"])==20+(t-1)/2
    page = (tmp_path/"task-count"/tag/"128k.md").read_text()
    assert f"| {tasks[0]} | 10.00 | — | **10.00** | — | 20.00 |" in page
    assert f"| {tasks[2]} | 22.00 | — | *12.00* | — | **22.00** |" in page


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
        for n in GRID:
            for k in range(1,t+1):
                arms[n,k,"inflora_immediate"] = [right[k-1]]
                if tag==TRACK:
                    arms[n,k,"plain_immediate"] = [left[k-1]]
                    if (n,k) in expected:
                        arms[n,k,"plain"] = left
        return expected,arms

    monkeypatch.setattr(report,"gather",sample)
    # This synthetic grid contains scores, not archives. Supply the per-question counts separately.
    counts = dict(immediate=48,final=47,both=44,lost=4,gained=3,neither=205,lost_invalid=1)
    monkeypatch.setattr(report,"paired_hits",lambda arms,n,arm:
                        [counts]*9+[dict(counts,immediate=51,final=51,both=51,lost=0,gained=0,lost_invalid=0)])
    monkeypatch.setattr(report,"REPORT",tmp_path)
    from .protocol import csv_file
    for tag in TAGS:
        if tag.endswith("-trace"):
            _,_,overview,detail = report.paired(tag)
            sample_model = detail[0]["mixed_model"]
            rows = []
            for row in overview:
                scores = {f"{key}_raw_{arm}":row[f"{key}_{arm}"] for arm in ("inflora","mixed")
                          for key in ("all","seen")}
                rows.append(dict(tag=tag,budget=row["budget"],k=row["k"],mixed_model=sample_model,
                                 inflora_model=sample_model,raw_immediate=row["all_inflora_immediate"],**scores))
            csv_file(tmp_path/"tables"/tag/"format.csv",rows)
            (tmp_path/"exposure"/tag).mkdir(parents=True)
            (tmp_path/"exposure"/tag/"format.md").touch()
            (tmp_path/"tables"/tag/"whitespace.csv").touch()
    totals = report.run(final=True)
    assert len(read_csv(tmp_path/"tables"/TRACK/"changes.csv"))==180
    assert "| 4k | 串行原始 LoRA | 432 | 423 | 396 | 36 | 27 | 1845 | 9 |" in (
        tmp_path/"exposure"/TRACK/"immediate.md").read_text()
    assert [sum(c[key] for c in totals) for key in ("points","exposure","prefix","inflora","new_mixed")]==[
        81,36,50,81,45]
    assert sum(c["plain"] for c in totals)==54
    assert sum(c["inflora_immediate"] for c in totals)==324
    assert sum(c["plain_immediate"] for c in totals)==90
    table = read_csv(tmp_path/"tables/means.csv")
    assert len({(r["tag"],r["budget"],r["k"]) for r in table})==len(table)==81
    assert sum(len(read_csv(tmp_path/"tables"/t/"tasks.csv")) for t in TAGS)==774
    assert sum(len(read_csv(tmp_path/"tables"/t/"immediate.csv")) for t in TAGS)==324
    stages = read_csv(tmp_path/"tables"/TRACK/"serial.csv")
    assert not any((tmp_path/"tables"/t/"serial.csv").exists() for t in TAGS if t!=TRACK)
    matched = {(r["tag"],r["budget"],r["k"]):r for r in table}
    assert len(stages)==100
    crg = (tmp_path/"exposure"/TRACK/"README.md").read_text()
    assert "prefix-extra.png" not in crg and "## 串行原始 LoRA" in crg
    assert "| [128k](immediate.md#总暴露量-128k) | 50.00 | 50.00 | 50.00 | +0.00 | +0.00 |" in crg
    task = tmp_path/"task-count"
    assert {p.name for p in (task/TRACK).glob("*.md")}=={"4k.md","16k.md","64k.md","128k.md","256k.md"}
    assert "prefix-extra.png" in (task/"README.md").read_text()
    page = (task/TRACK/"128k.md").read_text()
    assert "| 2 | binary_alternation | 25,600 | 50.00 | 50.00 | 50.00 | 50.00 | +0.00 |" in page
    assert "| 2 | binary_alternation | 25,600 | 50.00 | 10.00 | 10.00 | 10.00 | −40.00 |" in page
    assert "### 串行原始 LoRA 的阶段矩阵" in page and "### 串行 InfLoRA 的阶段矩阵" in page
    for r in stages:
        pair = matched[r["tag"],r["budget"],r["k"]]
        assert pair["seen_"+r["method"]]==r["seen_mean"] and pair["all_"+r["method"]]==r["all_mean"]
    assert not (tmp_path/"README.md").exists()  # The curated index is not a generator output.
    page = (tmp_path/"exposure/README.md").read_text()
    assert "[50.00](inkling-trace/immediate.md#总暴露量-256k)" in page
    assert "[13.75](inkling-trace/immediate.md#总暴露量-256k)" in page
    suite = (tmp_path/"exposure/inkling-trace/README.md").read_text()
    assert "| [256k](immediate.md#总暴露量-256k) | 50.00 | 13.75 | 13.75 | −36.25 |" in suite
    assert "串行原始 LoRA" not in suite
    fmt = tmp_path/"tables"/"inkling-trace"/"format.csv"
    current = read_csv(fmt)
    for rows in (current[:-1],current[:-1]+current[:1]):
        csv_file(fmt,rows)
        with pytest.raises(ValueError,match="Duplicate or missing TRACE"):
            report.generate("inkling-trace",True)


def test_crg_question_ids_and_turnover():
    from .paired_answers import changes
    hit = dict(correct=True,format_valid=True,finish_reason="stop")
    wrong = dict(hit,correct=False)
    invalid = dict(wrong,format_valid=False,finish_reason="length")
    early = dict(a=hit,b=hit,c=wrong,d=invalid,e=hit)
    late = dict(e=wrong,d=invalid,c=hit,b=invalid,a=hit)
    assert changes(early,late)==dict(rows=5,immediate=3,final=2,both=1,lost=2,gained=1,neither=1,
                                    lost_invalid=1,lost_length=1)
    with pytest.raises(ValueError,match="Different immediate"):
        changes(early,dict(a=hit,b=hit,c=wrong,e=hit,f=invalid))


def test_mean_panels_use_distinct_serial_observations():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from .figure import means
    row = dict(all_plain_immediate="51",all_plain_final="25",all_inflora_immediate="45",
               all_inflora_final="43",all_mixed="46")
    fig = means({(1000,10):row,(2000,10):dict(row,all_plain_immediate=""),
                 (4000,2):dict(row,all_mixed="99")})
    left,right = fig.axes
    assert left.get_ylim()==right.get_ylim() and left.get_ylim()[1]>=51
    assert left.get_xscale()==right.get_xscale()=="log"
    assert [l.get_gid() for l in left.lines]==["inflora-immediate","plain-immediate"]
    assert [l.get_gid() for l in right.lines]==["mixed-final","inflora-final","plain-final"]
    assert [l.get_ydata()[0] for ax in (left,right) for l in ax.lines]==[45,51,46,43,25]
    assert isnan(left.lines[1].get_ydata()[1]) and right.lines[2].get_ydata()[1]==25
    assert all(isnan(l.get_ydata()[2]) for ax in (left,right) for l in ax.lines)
    plt.close(fig)


@pytest.mark.parametrize("tag,arm",[(tag,"inflora") for tag in TAGS]+[(TRACK,"plain")])
def test_exposure_overlays_against_task_scores(tag,arm):
    from statistics import fmean
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from .figure import exposure_comparison
    from .protocol import read_csv
    from .report import REPORT, fmt

    folder = REPORT/"tables"/tag
    rows = {(int(r["budget"]),int(r["k"])):r for r in read_csv(folder/"averages.csv")}
    tasks = read_csv(folder/"immediate.csv")
    fig = exposure_comparison(tag,rows,arm)
    ax, = fig.axes
    assert ax.get_xscale()=="log" and len(ax.lines)==3
    assert all(list(line.get_xdata())==list(GRID) for line in ax.lines)
    assert len({line.get_marker() for line in ax.lines})==3
    labels = {item.get_gid():item.get_text() for item in ax.texts if item.get_gid()}
    for i,n in enumerate(GRID):
        group = [r for r in tasks if int(r["budget"])==n]
        assert len(group)==len(settings(tag)[2])
        expected = [fmean(float(r[key]) for r in group)
                    for key in ("mixed",arm+"_immediate",arm+"_final")]
        assert [line.get_ydata()[i] for line in ax.lines]==pytest.approx(expected)
        mixed,immediate,final = expected
        delta = "all-delta-pp" if arm=="inflora" else "all-plain-delta-pp"
        assert labels[f"{delta}-{n}"]==fmt(final-mixed,True)
        assert labels[f"all-{arm}-change-pp-{n}"]==fmt(final-immediate,True)
    plt.close(fig)


def test_exposure_overlay_does_not_substitute_partial_stages():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from .figure import exposure_comparison
    row = dict(all_mixed=10,all_plain_immediate=50,all_plain_final=20)
    fig = exposure_comparison(TRACK,{(4000,2):row,(1000,10):dict(row,all_plain_immediate="")},"plain")
    mixed,now,last = fig.axes[0].lines
    assert isnan(now.get_ydata()[0]) and last.get_ydata()[0]==20
    assert all(isnan(line.get_ydata()[2]) for line in (mixed,now,last))
    with pytest.raises(ValueError,match="Unmeasured"):
        exposure_comparison("ouro-trace",{},"plain")
    plt.close(fig)


@pytest.mark.parametrize("tag,arm,n",[(tag,"inflora",None) for tag in TAGS]+[(TRACK,"plain",None)]+
                         [(TRACK,None,n) for n in budgets(TRACK)])
def test_task_panels_reconstruct_parent_mean(tag,arm,n):
    from statistics import fmean
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from .figure import task_grid
    from .protocol import read_csv
    from .report import REPORT, fmt

    folder = REPORT/"tables"/tag
    scores = {(int(r["budget"]),int(r["k"]),r["task"]):r for r in read_csv(folder/"tasks.csv")}
    overview = {(int(r["budget"]),int(r["k"])):r for r in read_csv(folder/"averages.csv")}
    endpoints = {(int(r["budget"]),r["task"]):r for r in read_csv(folder/"immediate.csv")}
    tasks = settings(tag)[2]
    if n is None:
        x = list(GRID)
        points = [(b,len(tasks)) for b in GRID]
        keys = ("mixed",arm+"_immediate",arm+"_final")
        prefix = "all_"
    else:
        x = list(range(1,len(tasks)+1))
        points = [(n,k) for k in x]
        keys = ("mixed","inflora","plain")
        prefix = "seen_"
        stages = {(int(r["k"]),r["method"]):r for r in read_csv(folder/"serial.csv") if int(r["budget"])==n}
    fig = task_grid(tag,scores,arm=arm,n=n)
    assert len(fig.axes)==len(tasks)
    for i,(ax,task) in enumerate(zip(fig.axes,tasks,strict=True),1):
        assert ax.get_xscale()==("log" if n is None else "linear")
        assert len(ax.patches)==int(n is not None and i>1)
        labels = {t.get_gid():t.get_text() for t in ax.texts}
        for key,line in zip(keys,ax.lines,strict=True):
            assert list(line.get_xdata())==x
            assert line.get_gid()==f"task-{i:02}-"+key.replace("_","-")
            y = line.get_ydata()
            assert labels[line.get_gid()+"-end"]==fmt(y[-1])
            for (b,k),value in zip(points,y,strict=True):
                if k<i:
                    assert isnan(value)
                elif n is None:
                    assert value==float(endpoints[b,task][key])
                elif key=="mixed":
                    assert value==float(scores[b,k,task]["mixed"])
                else:
                    assert value==float(stages[k,key][task])
                    if k==i:
                        assert value==float(endpoints[b,task][key+"_immediate"])
                    if k==len(tasks):
                        assert value==float(endpoints[b,task][key+"_final"])
    for j,(b,k) in enumerate(points):
        for index,key in enumerate(keys):
            mean = fmean(ax.lines[index].get_ydata()[j] for ax in fig.axes[:k])
            assert mean==float(overview[b,k][prefix+key])
    plt.close(fig)


def test_task_panels_preserve_missing_and_zero_scores():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from .figure import task_grid
    task = settings(TRACK)[2][0]
    data = {(1000,10,task):dict(mixed="0",plain_immediate="",plain_final="5"),
            (2000,2,task):dict(mixed="45",plain_immediate="52",plain_final="20")}
    fig = task_grid(TRACK,data,arm="plain")
    mixed,now,last = fig.axes[0].lines
    assert mixed.get_ydata()[0]==0 and isnan(now.get_ydata()[0]) and last.get_ydata()[0]==5
    assert all(isnan(line.get_ydata()[1]) for line in (mixed,now,last))
    plt.close(fig)
    for args in (dict(arm="plain"),dict(n=128000),dict(n=128000,arm="inflora")):
        with pytest.raises(ValueError,match="Unmeasured"):
            task_grid("inkling-trace",{},**args)


def test_crg_response_binding():
    import gzip
    import json
    from io import BytesIO
    from zipfile import ZipFile
    from experiments.ouro_crg_full_sft.common import digest
    from .paired_answers import decisions
    ids = [str(i) for i in range(256)]
    items = [dict(id=key,correct=i<64,format_valid=True,finish_reason="stop") for i,key in enumerate(ids)]
    row = dict(budget=4000,step=25,task="base_conversion",responses=digest(items),ids=digest(ids),
               rows=256,metric="pass@1",score=25)
    with ZipFile(BytesIO(),"w") as z:
        z.writestr("diagonal/ouro-crg/4000/eval/000025/primary/base_conversion.jsonl.gz",
                   gzip.compress(b"\n".join(json.dumps(x).encode() for x in items)))
        assert sum(d["correct"] for d in decisions(z,"diagonal",row).values())==64
        for wrong in (dict(row,score=26),dict(row,ids=digest(ids[::-1])),dict(row,responses="other")):
            with pytest.raises(ValueError,match="Unmatched CRG"):
                decisions(z,"diagonal",wrong)


def test_keep_three_task_count_averages_separate():
    from .observations import extend
    tag,t,n = TRACK,10,4000
    rows = controls(tag)[n,t,"lora"]
    def at(*values):
        return [dict(v,score=values[i] if i<len(values) else 0) for i,v in enumerate(rows)]
    arms = {(n,1,"plain"):at(20),(n,2,"plain"):at(10,80),(n,t,"plain"):at(5,50),
            (n,1,"inflora"):at(0),(n,2,"inflora"):at(25,60),(n,t,"inflora"):at(40,35)}
    total,detail = summarize(tag,n,2,planned(tag)[n,2],rows,arms[n,2,"inflora"])
    extend(arms,t,total,detail)
    assert [total[k] for k in ("seen_plain_immediate","seen_plain","seen_plain_final")]==[50,45,27.5]
    assert [total[k] for k in ("seen_inflora_immediate","seen_inflora","seen_inflora_final")]==[30,42.5,37.5]
    assert [total[k] for k in ("new_plain_immediate","new_plain_final")]==[80,50]
    assert total["all_plain_immediate"] is None and total["all_inflora_change_pp"] is None
    assert detail[1]["inflora_change_pp"]==-25 and detail[2]["plain_immediate"] is None
    assert detail[9]["plain_change_pp"]==detail[9]["inflora_change_pp"]==0
    assert total["seen_plain_delta_pp"]==pytest.approx(45-total["seen_mixed"])


def test_plot_only_available_sequential_lora_points():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from .figure import prefixes
    rows = {(128000,1):dict(seen_mixed="10",seen_inflora="11",seen_plain="10"),
            (128000,2):dict(seen_mixed="50",seen_inflora="25",seen_plain="0.0"),
            (256000,1):dict(seen_mixed="30",seen_inflora="20",seen_plain="")}
    fig = prefixes(TRACK,rows)
    assert len(fig.axes[0].lines)==3
    assert list(fig.axes[0].lines[2].get_ydata()[:2])==[10.,0.]
    assert all(map(isnan,fig.axes[1].lines[2].get_ydata()))
    plt.close(fig)

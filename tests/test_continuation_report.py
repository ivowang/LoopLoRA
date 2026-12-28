import pytest


def test_task_rates_and_total_coverage_have_different_denominators():
    from experiments.loop_continuation.report import average_fraction,counts
    rows=[dict(arm="lora-adam",lost=n,at_repair=x) for n,x in ((10,8),(0,0),(20,1))]
    assert average_fraction(rows,"at_repair","lost")==pytest.approx(.425)
    assert average_fraction(rows[1:2],"at_repair","lost") is None
    assert counts(rows,"lost at_repair")==dict(lost=30,at_repair=9)


def test_intervention_means_pool_on_positions_not_numbers_of_tasks():
    from experiments.loop_continuation.report import contrast
    rows=[dict(n=n,hidden=0,reverse=0,hidden_any=0,reverse_any=0,
               d_on=x,d_no=1.,interaction=-1,d_nn=x,abs_d_on=abs(x),abs_d_no=1.,
               abs_interaction=1.,abs_d_nn=abs(x)) for n,x in ((3,1.),(1,-2.))]
    row=contrast(rows)
    assert row["n"]==4 and row["d_on"]==.25 and row["abs_d_nn"]==1.25
    assert row["macro_d_on"]==-.5


def test_extra_calibration_budget_is_a_distinct_subset():
    from experiments.loop_continuation.report import cost
    entries=[dict(i=i,split=s,rows=n,backward=20,batches=23,selected=20,extra_dev_vjp=z,
           peak=10,extraction_peak=8,with_probes=6,baseline=2,
           forward_seconds=1,vjp_seconds=2,compression_seconds=3,evaluation_seconds=4,
           statistics_and_oracle_seconds=5,elapsed=30,audit_seconds=z/2)
           for s,n,z in (("train",1600,0),("dev",256,20)) for i in range(1,10)]
    results=[dict(i=i,questions=i,entries=i*12,relative=.00001,seconds=.4,rows=64)
             for i in range(1,10)]
    cal=dict(panels=entries,elapsed=570,replay=dict(step_seconds=2,elapsed=6),
             audit=dict(elapsed=10,results=results))
    probe=dict(elapsed=100,records=[dict(calls_checked=2*(10-i)) for s in (0,1) for i in range(1,10)],
               train=dict(elapsed=200,cells=[dict(n=1600) for j in range(54)]))
    row=cost("lora-adam",probe,cal)
    assert row["train_rows"]==14400 and row["train_backward"]==180
    assert row["train_vjp_seconds"]==18 and row["train_elapsed"]==270
    assert row["dev_extra_dev_vjp"]==180 and row["control_vjp"]==9
    assert row["total_seconds"]==886
    entries[0]["backward"]=50
    with pytest.raises(ValueError):
        cost("lora-adam",probe,cal)


def test_rolling_reference_and_contributions_are_grounded_in_the_matching_fold():
    from experiments.loop_continuation.report import decompose
    import math
    trace=dict(arm="lora-adam",split="train")
    fit=[dict(**trace,k="3",fold="0",status="ok",train_events="2",train_n="10",train_max_k="2")]
    preds=[dict(**trace,i="1",k="3",y=str(y),fold="0",status="ok",ll_base=b,ll_on=e)
           for y,b,e in [(1,.6,.1),(0,.3,.2),(0,.1,.4)]]
    stat=dict(**trace,subset="all",level="overall",k="",i="",status="ok",scored_n="3",
              scored_events="1",dll_on="0.1")
    x=decompose(preds,[stat],fit)[0]
    assert x["ll_prior"]==pytest.approx(-(math.log(.2)+2*math.log(.8))/3)
    assert x["dll_event"]==pytest.approx(.5/3)
    assert x["dll_survivor"]==pytest.approx(-.2/3)
    stat["status"]="sparse"
    assert decompose(preds,[stat],fit)[0]["ll_prior"] is None
    fit[0]["train_max_k"]="3"
    with pytest.raises(ValueError):
        decompose(preds,[stat],fit)


def test_omission_check_does_not_refit_or_change_the_original_predictions():
    from experiments.loop_continuation.report import omit_stage
    preds=[dict(arm="inflora-adam",split="dev",status="ok",k=str(k),group=str(i),
           ll_base=.5,ll_on=.5-.1*(k-3),y=str(i%2)) for k in (3,4) for i in range(10)]
    preds.append(dict(arm="inflora-adam",split="dev",status="no_history"))
    rows=omit_stage(preds)
    assert len(rows)==2
    assert rows[0]["omit_k"]==3 and rows[0]["scored_n"]==10 and rows[0]["dll_on"]==pytest.approx(.1)
    assert rows[1]["omit_k"]==4 and rows[1]["dll_on"]==pytest.approx(0)
    assert omit_stage(preds[1:])[1]["dll_on"] is None


def test_first_opportunity_has_no_prior_transition_for_same_old_task():
    from experiments.loop_continuation.report import arrival
    data=[dict(arm="inflora-adam",split="train",i=2,k=k,status="ok",y=i%2,group=str(i),
               ll_base=.4,ll_on=.45 if k==3 else .38,ll_no=.5,ll_both=.6,ll_flex=.55,ll_flex_on=.53)
          for k in (3,4,5) for i in range(10)]
    out=arrival(data)
    assert len(out)==2
    assert out[0]["window"]=="first" and out[0]["scored_n"]==10
    assert out[0]["dll_on"]==pytest.approx(-.05)
    assert out[1]["window"]=="later" and out[1]["dll_on"]==pytest.approx(.02)
    assert arrival(data[1:])[0]["dll_on"] is None


def test_replacement_directions_are_exclusive_and_do_not_add_twice():
    from experiments.loop_continuation.report import combined_restorations
    x=dict(lost="12",at="10",natural="9",observable="8",unambiguous="7",comparable="6",
           prefix_only="2",last_only="1",each_alone="1",neither="2",tie_on="1",tie_no="0",
           prefix_restores="3",last_restores="2")
    r=combined_restorations([x]*9)
    assert r["comparable"]==54 and r["each_alone"]==9 and r["prefix_restores"]==27
    with pytest.raises(ValueError):
        combined_restorations([x]*8+[dict(x,each_alone="2")])

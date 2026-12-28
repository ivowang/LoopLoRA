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


def test_tail_of_joint_max_can_trigger_when_neither_path_exceeds_one():
    from experiments.loop_continuation.report import benefit
    def make(x,y,joint,full=.2,any=.3):
        return dict(actual_full_tail=x,actual_last_tail=y,actual_tail=joint,
                    actual_full_unsafe=full,actual_unsafe=any)
    rows=[make(1.,.8,1.25),make(1.4,.9,1.5),make(.4,1.1,1.2),
          make(.6,.6,1.+2.e-13),make(1.2,1.5,1.7)]
    out=benefit(rows)
    assert out["n"]==5 and out["both"]==1 and out["joint_only"]==1
    assert out["full_only"]==out["last_only"]==out["neither"]==1
    assert out["additional"]==2 and out["delta_unsafe"]==pytest.approx(.1)
    with pytest.raises(ValueError):
        benefit([make(1,2,1.25)])
    with pytest.raises(ValueError):
        benefit([make(.1,.2,.2,.2,.1)])


def test_offline_switch_cost_is_separate_and_counts_full_microbatches():
    from experiments.loop_continuation.report import switch_cost
    data=dict(arm="lora-adam",elapsed=60.,peak=42,steps=[
         dict(i=i,pairs=1,control_scores=4,batches=1,rows=50,full_forwards=16,
              examples=800,elapsed=3.) for i in range(1,10)])
    result=switch_cost(dict(arm="lora-adam",total_seconds=20.),data)
    assert result["total_seconds"]==20. and result["with_switches_seconds"]==80.
    assert result["switch_pairs"]==9 and result["switch_examples"]==7200
    assert result["switch_full_forwards"]==144 and result["switch_control_scores"]==36
    with pytest.raises(ValueError):
        switch_cost(dict(arm="lora-adam",total_seconds=20.),dict(data,arm="lora-penalty"))


def test_prefix_only_results_use_reverse_intervention_for_both_breakdowns():
    from experiments.loop_continuation.report import decompose,omit_stage
    key=dict(arm="inflora-adam",split="dev")
    fit=[dict(**key,k=k,fold="-1",status="ok",train_events="6",train_n="30",train_max_k="2")
         for k in (4,5)]
    data=[dict(**key,fold="-1",k=k,i=1,status="ok",group=str(i),y=i%2,
               ll_base=3.,ll_no=2.-i%2,ll_on=4.) for k in (4,5) for i in range(10)]
    metrics=[dict(**key,level="overall",subset="all",i="",k="",status="ok",
                  scored_n="20",scored_events="10",dll_on="-1",dll_no="1.5")]
    out=decompose(data,metrics,fit,"no")[0]
    assert out["dll_event"]==1. and out["dll_survivor"]==.5
    drop=omit_stage(data,"no")
    assert len(drop)==2 and all(d["dll_no"]==1.5 and "dll_on" not in d for d in drop)

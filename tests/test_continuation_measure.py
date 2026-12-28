import numpy as np
import pytest


def test_selected_interaction_and_masking():
    from experiments.loop_continuation.measure import effects, describe_effect
    from experiments.loop_continuation.analysis import compact
    from test_continuation import mini_panel
    _,_,i,raw = mini_panel()
    # q1 has a valid but reference-diverging earlier prefix
    raw["on"][0,3]=-2
    raw["on_gap"][0,3]=-2
    d=compact(i,raw)
    fields=effects(d,i)
    assert len(fields)==3
    early=fields[0]
    assert early["reachable"].tolist() == [True, False]
    assert early["hidden"].tolist() == [False, True]
    assert early["interaction"].tolist() == [3,7]
    np.testing.assert_allclose(early["d_nn"],early["d_on"]+early["d_no"]+early["interaction"])
    info=describe_effect(early,"surviving")
    assert info["n"]==1 and info["hidden"]==1
    assert describe_effect(early,"reachable_surviving")["n"]==0


def test_coverage_reaches_selected_exit_events():
    from experiments.loop_continuation.measure import anchors, opportunities
    from experiments.loop_continuation.analysis import compact
    from test_continuation import mini_panel
    _,_,i,raw=mini_panel()
    d=compact(i,raw)
    counts=anchors(d)
    assert counts["questions"]==3 and counts["chosen"]==2 and counts["at_exit_pass"]==2
    assert counts["exit_reference"]==2 and counts["at_reached_y"]==1
    eligible=opportunities(i,d)
    assert eligible == dict(candidates=4, events=1, at_pick=2, at_pick_events=1,
                            reached=0, reached_events=0)


def test_first_transition_post_exit_is_not_a_forecast():
    from experiments.loop_continuation.measure import opportunities
    from experiments.loop_continuation.analysis import compact
    from test_continuation import mini_panel
    _,_,i,raw=mini_panel()
    d=compact(i,raw)
    # All three become wrong immediately. No future score can be predicted.
    d["passed"][1,:]=0
    assert sum(opportunities(i,d).values())==0


def test_truncation_is_a_reference_difference_not_a_word_or_backend_error():
    from experiments.loop_continuation.measure import tables
    from experiments.loop_continuation.analysis import compact
    from test_continuation import mini_panel
    arm,split,i,raw=mini_panel()
    raw["emitted"][1,0] = -1
    d=compact(i,raw)
    out=tables(dict(train={split:[1,0]}),{i:d},arm,split,list("abcdefghi"))
    row=out["backend"][1]
    assert row["truncated"]==1 and row["unambiguous"]==2 and row["disagree"]==1
    first=out["coverage"][0]
    assert first["lost"]==first["at_pick"]==first["at_repair"]==2
    assert first["word_at_repair"]==first["word_at_pick"]==1
    assert first["truncated"]==1 and first["native_unambiguous"]==1
    assert first["pick_return_c"]==0 and first["pick_return_rival"]==1
    assert first["pick_rival_unique_n"]==first["pick_rivals_differ"]==1
    assert (first["pick_distinct_c"],first["pick_distinct_rival"],first["pick_other"])==(0,1,0)
    assert out["matched"][0]["repair_hits"]==1 and out["matched"][0]["repair_word_hits"]==0
    assert out["effects"][0]["now_gap"]==1 and out["effects"][0]["old_gap"]==3
    assert out["anchors"][0]["median_pos"]==.5


def test_backend_ties_outside_the_common_prefix_do_not_hide_disagreement():
    from experiments.loop_continuation.analysis import compact, coverage
    from test_continuation import mini_panel
    _,_,i,raw=mini_panel()
    raw["new_fourth"][0,4]=2
    raw["now_tie4"][0,5]=True
    d=compact(i, raw)
    assert d["strict_native"][1,2] and not d["same_native"][1,2]
    first = coverage(i,d,"first")
    assert first["at_old_emitted"]==1 and first["flip_to_c"]==1


def test_greedy_retention_counts_gains_and_recovery_separately():
    from experiments.loop_continuation.measure import retention
    from test_continuation import mini_panel
    _,_,i,d=mini_panel()
    d["passed"][0,2]=0
    rows=retention(d,i)
    assert [r["k"] for r in rows]==[7,8,9,10]
    assert [r["lost"] for r in rows]==[0,1,0,1]
    assert [r["gained"] for r in rows]==[0,1,1,1]
    assert [r["recovered"] for r in rows]==[0,0,1,1]
    assert [r["first_loss"] for r in rows]==[0,1,0,1]
    assert [r["correct"] for r in rows]==[2,2,3,2]


def test_restoration_uses_the_first_vllm_deviation_and_identical_reference_prefix():
    from experiments.loop_continuation.analysis import compact,restorations
    from test_continuation import mini_panel
    _,_,i,raw=mini_panel()
    raw["now_gap"][0,0]=-1.
    raw["on_gap"][0,0]=.2
    raw["no_gap"][0,0]=-.4
    raw["now_gap"][-1,3]=-1.
    raw["new_fourth"][-1,3]=5
    d=compact(i,raw)
    r=restorations(i,d,"first","repair")
    # q0 lost at pos 0, apparently repaired only by restoring the old prefix.
    # q1 initially passed with a non-reference string, so its later error is excluded.
    assert r["lost"]==r["at"]==2 and r["comparable"]==1
    assert (r["prefix_only"],r["last_only"],r["each_alone"],r["neither"])==(1,0,0,0)
    assert r["prefix_restores"]==1 and not r["last_restores"]
    assert restorations(i,d,"final","all")["comparable"]==0
    assert restorations(i,d,"first","stable")["comparable"]==0
    raw["on_gap"][0,0]=0
    raw["no_gap"][0,0]=1
    r=restorations(i,compact(i,raw),"first","pick")
    assert r["last_only"]==r["tie_on"]==1
    raw["emitted"][1,0]=3
    assert restorations(i,compact(i,raw),"first","repair")["comparable"]==0

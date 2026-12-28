"""Reject mixed stages, altered native scores and mismatched anonymous bundles."""
from pathlib import Path

import numpy as np
import pytest


def test_pack_is_bijective(tmp_path):
    from experiments.loop_continuation.evidence import bundle, unpack
    path = tmp_path/"arm.npz"
    panels = {i:dict(one=np.arange(i), two=np.zeros((3,i))) for i in range(1,10)}
    h = bundle(path, panels)
    data = unpack(path,h)
    assert len(data)==9
    np.testing.assert_array_equal(data[9]["one"], panels[9]["one"])
    with pytest.raises(ValueError):
        unpack(path,"bad-hash")
    with pytest.raises(ValueError):
        bundle(path, {2:panels[2]})
    panels[1]["target"] = np.zeros((2,4))
    with pytest.raises(ValueError):
        bundle(path, panels)


def test_loaded_panel_invariants():
    from experiments.loop_continuation.evidence import validate_panel
    from experiments.loop_continuation.analysis import compact
    from test_continuation import mini_panel
    arm, split, i, raw = mini_panel()
    d = compact(i,raw)
    validate_panel(i,d,raw["passed"])
    d["passed"][1,1] = 0
    with pytest.raises(ValueError):
        validate_panel(i,d,np.array([[1,1,1],[0,1,1],[1,1,1],[1,0,1]]))


def test_risk_row_identity():
    from experiments.loop_continuation.evidence import validate_calibration
    from experiments.loop_continuation.risk import centered,hash_rows
    from experiments.loop_continuation.analysis import compact
    from test_continuation import mini_panel
    arm,split,i,raw = mini_panel()
    d=compact(i,raw)
    q = np.array([0,1])
    cg = {"q":q,"pos":np.array([0,1]),"denom":np.array([4.,5.]),"raw":np.zeros((4,2,14)),
          "erosion":np.zeros((2,2,14)),"local":np.zeros((7,2)),"hashed":np.zeros((2,33,14))}
    for name in ("merged_hashed","lowrank","merged_lowrank"):
        cg[name]=cg["hashed"].copy()
    validate_calibration(d,cg,split,i,None,1)
    cg["merged_hashed"][0,0,-1] = 10.
    with pytest.raises(ValueError):
        validate_calibration(d,cg,split,i,None,1)


def test_training_grades_must_match_an_independent_ordered_receipt():
    from experiments.loop_continuation.evidence import checked_grades, grade_sha
    good = [1,1,0,0]
    rec = dict(n=4,correct=2,pass_sha=grade_sha(good))
    checked_grades(rec,np.array(good,dtype=np.int8))
    with pytest.raises(ValueError):
        checked_grades(rec,np.array([0,1,1,0]))
    with pytest.raises(ValueError):
        grade_sha([2,0,0,0])


def test_direct_gradient_control_is_dev_only_and_uses_every_nonempty_task():
    from experiments.loop_continuation.evidence import validate_audit
    panels=[dict(split="dev",i=1,selected=4),dict(split="dev",i=2,selected=0),
            dict(split="train",i=3,selected=10)]
    good=dict(i=1,questions=2,entries=24,relative=0.00001,seconds=1,rows=64)
    validate_audit(panels,[good])
    for bad in ([],[good,good],[dict(good,i=3)],[dict(good,entries=48)],[dict(good,relative=.1)]):
        with pytest.raises(ValueError):
            validate_audit(panels,bad)


def test_bundle_refuses_indirect_ids_and_mixed_groups(tmp_path):
    from experiments.loop_continuation.evidence import bundle, check_prompts
    from experiments.loop_continuation.positions import prompt_group
    refs=[{"prompt":"aaaa"},{"prompt":"bbbb"}]
    d=dict(group=np.array([prompt_group(r["prompt"]).encode() for r in refs]))
    check_prompts(d,refs)
    with pytest.raises(ValueError):
        check_prompts(d,refs[::-1])
    for key in ("new_fourth","second3","new_second4","target"):
        panels={i:{key:np.array([13])} for i in range(1,10)}
        with pytest.raises(ValueError):
            bundle(tmp_path/"foo.npz",panels)


def test_retrospective_margins_must_match_the_blind_draw_at_overlap():
    from experiments.loop_continuation.evidence import validate_panel
    from experiments.loop_continuation.analysis import compact
    from test_continuation import mini_panel
    _,_,i,raw=mini_panel()
    d=compact(i,raw)
    validate_panel(i,d,raw["passed"])
    d["deviation_on_gap"][0,0]+=1
    with pytest.raises(ValueError):
        validate_panel(i,d,raw["passed"])


def test_raw_gaps_are_checked_for_every_deviation_even_without_selection():
    from experiments.loop_continuation.evidence import check_deviations
    from experiments.loop_continuation.analysis import compact
    from test_continuation import mini_panel
    _,_,i,raw=mini_panel()
    raw["now_gap"][0,0]=-1.
    d=compact(i,raw)
    check_deviations(d,raw)
    d["deviation_on_gap"][0,1]+=1.
    with pytest.raises(ValueError):
        check_deviations(d,raw)

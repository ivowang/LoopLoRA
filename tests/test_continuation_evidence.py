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

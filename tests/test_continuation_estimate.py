import numpy as np
import pytest


def fixture(i=2, n=4, value=2.):
    from experiments.loop_continuation.risk import centered, hash_rows
    d = dict(oo=np.full(n,value), nn=np.full((10-i,n), value+.5),
             on=np.full((10-i,n),value-.5))
    # At all future points the prefix improves by 1, the final call degrades by .5.
    # The exit response itself is nonzero, so failing to difference is visible.
    raw=np.zeros((4,n,14))
    raw[0,:,i-1]=1
    raw[-1,:,i-1]=-.7
    raw[1,:,i:10]=2
    raw[-1,:,i:10]=-1.2
    raw[-1,:,11]=3.
    raw[-1,:,10]=1.5
    raw[0,:,10]=.5
    raw[2,:,12]=2.
    diff=raw-raw[:,:,[i-1]]
    e=-np.stack((diff.sum(0),diff[-1]))/value
    z=centered(hash_rows(i,np.arange(n),32),np.stack((e.mean(0),(e[0]-e[1])*.5)))
    local=np.tile(np.array([1.0,1.5,.5,.85,.68,1.2,.54])[:,None],(1,n))
    return d, dict(raw=raw,denom=d["oo"], erosion=e, local=local, hashed=z, lowrank=z)


def test_score_changes_distinguishes_ties_and_measures_new_rival_crossings():
    from experiments.loop_continuation.estimate import changes
    actual=np.array([0.,1,-2,-1,-.2])
    approx=np.array([.25,-.2,-1.2,0,-1.2])
    x=changes(actual,approx,np.ones(5))
    assert x["n"]==5 and x["true_zero"]==x["pred_zero"]==1
    assert x["nonzero_pair"]==3 and x["same_sign"]==2
    assert (x["true_unsafe"],x["pred_unsafe"],x["true_tie"])==(2,2,1)
    assert (x["tp"],x["fp"],x["fn"])==(1,1,1)
    assert x["rmse_ratio"]==pytest.approx(np.linalg.norm(actual-approx)/np.linalg.norm(actual))
    x=changes(np.zeros(4),np.zeros(4))
    assert x["pearson"] is None and x["true_unsafe"] is None and x["rmse_ratio"] is None
    with pytest.raises(ValueError):
        changes(np.array([np.inf]),np.ones(1))


def test_endpoints_and_affine_intercepts():
    from experiments.loop_continuation.estimate import point, risk_row, calls
    d,c=fixture()
    obs=point(d,c,2,10)
    np.testing.assert_allclose(obs.by_call[:,0],[-1,2,0,-.5])
    np.testing.assert_allclose(obs.measured,obs.linear)
    # A large positive prefix offsets the last-call erosion.
    flags=calls(obs.by_call)
    assert flags["cross_negative"]==4 and flags["opposite"]==4
    assert flags["energy_ratio"]==pytest.approx(.25/5.25)
    row=risk_row([obs],c,10,False)
    assert row["actual_tail"]==pytest.approx(.25)
    assert row["upper"]==pytest.approx(.25)
    assert row["hashed"]==pytest.approx(.25)
    assert row["lowrank"]==pytest.approx(.25)
    assert row["full_tail"]==pytest.approx(-.25)
    assert row["approx_tail"]==pytest.approx(.25)
    assert row["actual_unsafe"]==0
    with pytest.raises(ValueError):
        point(d,c,2,2)


def test_random_probe_is_a_pure_displacement_and_history_is_task_weighted():
    from experiments.loop_continuation.estimate import point, risk_row
    from experiments.loop_continuation import risk
    d,c=fixture()
    e,f=fixture(3,1,.25)
    rand=point(d,c,2,None)
    np.testing.assert_allclose(rand.linear[0],-1.)
    np.testing.assert_allclose(rand.linear[1],0.)
    row=risk_row([rand],c,None,False)
    assert row["actual_tail"] is None
    assert row["hashed"]==pytest.approx(0.)
    for key in ("hashed","lowrank"):
        f["merged_"+key]=risk.merge(c[key],f[key],3,2)
    combined=risk_row([point(d,c,2,10),point(e,f,3,10)],f,10,True)
    assert combined["n"]==5 and combined["tasks"]==2
    assert combined["actual_unsafe"]==pytest.approx(.5)
    expected=risk.risks([-.25,-2.],[.25,2.])
    assert combined["upper"]==pytest.approx(expected["upper"])
    assert combined["actual_tail"]==pytest.approx(2.)


def test_local_derivatives_aligned_with_their_own_intervention():
    from experiments.loop_continuation.estimate import local_paths, changes
    _,c=fixture()
    pairs=local_paths(c)
    assert len(pairs)==6
    for path in ("exit_full","exit_last"):
        assert changes(*pairs[path])["mae"]==pytest.approx(0)
    actual={"fresh_full":.15,"fresh_last":.18,"rounded_full":.2,"rounded_last":.04}
    for path,error in actual.items():
        assert changes(*pairs[path])["mae"]==pytest.approx(error)


def test_triggering_uses_positive_part_and_distinguishes_the_error_stages():
    from experiments.loop_continuation.estimate import trigger
    x=trigger([1,2,0,1.1],[2,1,0,3])
    assert (x["fired"],x["positive"],x["tp"],x["fp"],x["fn"],x["tn"])==(2,2,1,1,1,1)
    assert x["mae"]==pytest.approx((1+1+1.9)/4)


def test_complete_tables_are_triangular_and_history_excludes_the_later_task():
    from experiments.loop_continuation.estimate import tables
    from experiments.loop_continuation.risk import merge
    ds,cs={},{}
    previous=None
    for i in range(1,10):
        if i==2:
            ds[i],cs[i]=dict(oo=np.empty(0)),dict(merged_hashed=previous,merged_lowrank=previous)
            continue
        d,c=fixture(i,i,2.)
        previous=merge(previous,c["hashed"],i,i-int(i>2))
        ds[i],cs[i]=d,dict(c,merged_hashed=previous,merged_lowrank=previous)
    out=tables(ds,cs,"lora-adam","dev",list("abcdefghi"))
    assert len(out["local"])==9*6
    rows=out["risk"]
    assert len(rows)==37+45+8+9
    assert len([r for r in rows if r["scope"]=="history" and r["k"]==10])==9
    latest=next(r for r in rows if r["scope"]=="history" and r["i"]==9)
    assert latest["tasks"]==8 and latest["n"]==43
    groups=[r for r in out["changes"] if r["level"]=="next" and r["path"]=="full"]
    assert len(groups)==1 and groups[0]["n"]==43 and groups[0]["rmse"]<1e-10
    assert sum(r["level"]=="cell" for r in out["changes"])==2*37
    assert all(r["positive"]==0 for r in out["triggers"] if r["ref"]=="actual_tail")


def test_the_tail_of_a_constant_at_one_never_triggers_a_penalty():
    from experiments.loop_continuation.estimate import trigger
    from experiments.loop_continuation.risk import risks
    for n in (20,21,111):
        a=risks(np.ones(n),np.ones(n))
        out=trigger([a["tail"]],[a["upper"]])
        assert out["tn"]==1 and out["fired"]==0 and out["false_positive_rate"]==0.
        assert out["near_ref"]==out["near_est"]==1
        assert out["false_among_fired"] is None
    out=trigger([1.1,1.2],[1.01,0.9])
    assert out["false_positive_rate"] is None and out["false_negative_rate"]==.5


def test_constant_estimate_has_no_correlation_even_after_roundoff():
    from experiments.loop_continuation.estimate import trigger
    assert trigger([.1]*3,[.2]*3)["pearson"] is None

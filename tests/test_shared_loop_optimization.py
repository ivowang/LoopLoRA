from copy import deepcopy

import pytest
import torch

from experiments.shared_loop import optimization as op


def _data():
    # H=[2,0], B0 A=[1,1], B1 A=[2,2]. Output width 1, latent rank 1.
    h = {"all":{"branches":[{"a":torch.tensor([[1.,0.]]), "b":torch.tensor([[1.]]), "c":torch.tensor([2.])}]}}
    shared = {"layers":{"x":{"a":torch.tensor([[1.,1.]]),"b0":torch.tensor([[1.]]),"b1":torch.tensor([[2.]])}},
              "moments":{"x":torch.tensor([3.,1.,2.])}}
    return {"shared":shared, "bank":{"x":h}}, {"h00":3., "h01":1., "h11":2., "J00":7., "J01":-2., "J11":5.}


def test_actual_protection_reconstructed_with_relative_normalizer_and_no_entry_cross_term():
    entry,row = _data()
    result = op.projection(entry,"x","sd_lora",row)
    den = (3+.0025)*10 + (2+.0025)*8
    assert result["denominator"] == pytest.approx(den)
    assert result["now"] == pytest.approx((3+.0025)*7/den)
    assert result["cross"] == pytest.approx(-4/den)
    assert result["lag"] == pytest.approx((2+.0025)*5/den)
    assert result["joint"] == pytest.approx(((3+.0025)*7-4+(2+.0025)*5)/den)
    with pytest.raises(ValueError):
        op.projection(entry,"x","sd_lora",row | {"h00":2.9})


def test_protection_of_a_single_host_is_the_relative_physical_weight_change():
    state,row = _data()
    state["shared"]["layers"] = {}
    state["shared"]["moments"]["x"] = torch.tensor([3.,0.,0.])
    row.update(J01=0.,J11=0.,h01=0.,h11=0.)
    metric = op.projection(state,"x","sd_lora",row)
    assert metric["joint"] == pytest.approx(7/4)
    assert metric["lag"] == metric["cross"] == 0.
    state["bank"]["x"]["all"]["branches"][0]["c"].zero_()
    assert op.projection(state,"x","sd_lora",row)["joint"] is None


def test_reconstruction_check_excludes_skipped_layers_but_rejects_wrong_zero_ids():
    entry,row = _data()
    d = op.projection(entry,"x","sd_lora",row)
    terms = {"x":d,"y":{"denominator":0.}}
    stats = dict(active=1, skipped=1, zero_denominators=["y"],min_denominator=d["denominator"],
                 max_denominator=d["denominator"], mode="joint",projections=2,
                 now=d["now"],lag=d["lag"],cross=d["cross"],block=d["now"]+d["lag"],
                 joint=d["joint"],penalty=d["joint"])
    assert op.verify_protection(terms,stats)["max_error"] < 1e-12
    for changed in ({"zero_denominators":["x"]},{"cross":0.},{"penalty":1.}):
        with pytest.raises(ValueError):
            op.verify_protection(terms,stats | changed)


def _grp(c,h,cosine,norm,step):
    return dict(ce=c,history=h,cosine=cosine,before_clip=norm,after_clip=norm/(5+1.e-6),step=step)


def test_combined_gradient_uses_squared_norms_including_global_clipping():
    point=dict(a=_grp(3,0,None,3,.003),b0=_grp(2,2,1.,4,.004),grad_norm=5,history_norm=2,update=3)
    out, groups = op.gradient(point)
    assert out["ratio"] == pytest.approx(2/13**.5)
    assert out["cosine"] == pytest.approx(2/13**.5)
    assert out["step"] == pytest.approx(.005)
    assert {g["group"] for g in groups} == {"a","b0"}
    bad = deepcopy(point)
    bad["a"]["after_clip"]=3.
    with pytest.raises(ValueError):
        op.gradient(bad)
    with pytest.raises(ValueError):
        op.gradient(point|{"history_norm":3.})


def test_sd_ratios_use_only_preexisting_direction_block():
    gram = torch.tensor([[1.,.5,-.2],[.5,1.,0.],[-.2,0.,1.]],dtype=torch.float64)
    a = [1.,-1.]
    b = [2.,-2.,-3.]
    result = op.sd_effect(gram,a,b)
    assert result["norm_before"] == 1
    assert result["norm_after"] == 2
    assert result["old_ratio"] == 2
    assert result["old_cosine"] == 1
    assert result["new_norm"] == 3
    assert op.sd_effect(gram,[0.,0.],b)["old_ratio"] is None
    assert op.sd_effect(gram,a,[0.,0.,2.])["old_cosine"] is None
    assert op.sd_effect(gram,a,[0.,0.,2.])["old_ratio"] == 0.
    with pytest.raises(ValueError):
        op.sd_effect(gram,a,a)


def test_sd_gram_includes_all_projections_without_shared_amplitudes():
    state,_ = _data()
    bank = state["bank"]
    bank["x"]["all"]["branches"].append({"a":torch.tensor([[0.,1.]]), "b":torch.tensor([[-1.]]),"c":torch.tensor([-9.])})
    bank["y"] = deepcopy(bank["x"])
    result=op.directions(bank)
    assert torch.equal(result,2.*torch.eye(2,dtype=torch.float64))
    with pytest.raises(ValueError):
        op.directions({})


def test_per_projection_csv_keeps_both_marginals_and_zero_denominators():
    import csv, gzip, io
    state,row = _data()
    kept = op.projection(state,"x","sd_lora",row)
    state["bank"]["x"]["all"]["branches"][0]["c"].zero_()
    state["shared"]["layers"].clear()
    skipped = op.projection(state,"x","sd_lora",row)
    pair = {"x":kept, "z":skipped}
    record = dict(active=1,skipped=1,mode="joint",projections=2,zero_denominators=["z"],
                  min_denominator=kept["denominator"],max_denominator=kept["denominator"],
                  now=kept["now"],lag=kept["lag"],cross=kept["cross"],joint=kept["joint"],
                  block=kept["now"]+kept["lag"],penalty=kept["joint"])
    stats = op.verify_protection(pair, record)
    assert stats["min_denominator"] == stats["max_denominator"] == kept["denominator"]
    rows = op.projection_rows({"stage":7},pair)
    saved = list(csv.DictReader(io.StringIO(gzip.decompress(op.compressed_csv(rows)).decode())))
    assert [r["projection"] for r in saved] == ["x","z"]
    assert [r["stage"] for r in saved] == ["7","7"]
    assert float(saved[0]["denominator"]) == kept["denominator"] and float(saved[1]["denominator"]) == 0.
    for k in ["now","lag","cross","joint"]:
        assert float(saved[0][k]) == kept[k]
        assert saved[1][k] == ""


@pytest.mark.parametrize("cosine",[.8,1.5,float("nan")])
def test_cancelled_invalid_group_cosines_do_not_pass_global_norm_check(cosine):
    def part(sign):
        return dict(ce=1.,history=1.,cosine=sign*cosine,before_clip=2**.5,
                    after_clip=2**.5/(2.+1e-6),step=.5)
    point = dict(a=part(1),b0=part(-1),grad_norm=2.,history_norm=2**.5,update=10)
    with pytest.raises(ValueError):
        op.gradient(point)


def test_require_all_groups_even_if_they_have_zero_gradient():
    p = dict(a={},b0={},b1={},amplitudes={},grad_norm=0.,history_norm=0.,update=1)
    with pytest.raises(ValueError):
        op.validate_groups("lag-sd-lora",p)
    op.validate_groups("lag-sd-lora",p | {"host":{}})
    with pytest.raises(ValueError):
        op.validate_groups("lag",p)


def test_verify_every_clipping_decision_and_the_exact_probe_step():
    rows = [{"stage":1,"update":i,"grad_norm":v, "clipped":int(i>1)}
            for i,v in enumerate([1.,2.,.4],1)]
    stages = {"1":{"updates":3,"clipped":1,"gradient_probes":[{"update":2,"grad_norm":2.}]}}
    op.verify_clipping(rows,stages)
    with pytest.raises(ValueError,match="optimizer steps"):
        op.verify_clipping(rows[:-1],stages)
    with pytest.raises(ValueError):
        op.verify_clipping([r | {"clipped":0} for r in rows], {"1":stages["1"]|{"clipped":0}})
    rows[1]["grad_norm"]=3.
    with pytest.raises(ValueError):
        op.verify_clipping(rows,stages)

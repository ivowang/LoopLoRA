"""Local projection drift on the predeclared frozen last-prompt-token panel."""
from copy import deepcopy
import math

import pytest
import torch

from experiments.shared_loop import fixed_inputs as fi


def factors(a, b):
    return torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)


def measured(x, delta, moments):
    a,b = (delta.host or delta.current)[0]
    zero = torch.zeros(b.shape[0],a.shape[1],dtype=torch.float64)
    maps = tuple(sum((v @ u for u,v in parts),zero) for parts in
                 (delta.host,delta.current,delta.previous))
    return fi.measure(x,maps,moments)


def test_lag_is_zero_on_first_pass_for_every_prompt_and_never_crosses_prompts():
    x = torch.tensor([[[2.], [4.]], [[-1.], [3.]]])
    unit = factors([[1]], [[1]])
    row = measured(x, fi.Delta((), (unit,), (unit,)), torch.tensor([4., 1., 2.]))
    assert row["U"] == 7.5
    assert row["V"] == 1.25
    assert row["C"] == 2.5
    assert row["E"] == 11.25
    assert row["joint"] == 11.25 and row["block"] == 8.75
    assert row["train"] == 8
    assert row["err_joint"] == 0 and row["err_block"] == pytest.approx(2.5 / 8.75)
    assert row["lag_fraction"] == pytest.approx(1.25 / 8.75)
    assert row["lag_interaction"] == pytest.approx(2.5 / 8.75)
    assert row["host_fraction"] == row["host_interaction"] == 0


def test_three_energies_and_estimates_match_independent_dense_products():
    gen = torch.Generator().manual_seed(21)
    def pair(r):
        return (torch.randn(r, 7, generator=gen, dtype=torch.float64),
                torch.randn(11, r, generator=gen, dtype=torch.float64))
    x = torch.randn(9, 4, 7, generator=gen, dtype=torch.float64)
    prev = torch.zeros_like(x)
    prev[:, 1:] = x[:, :-1]
    hp, cp, lp = (pair(2), pair(5)), (pair(3),), (pair(5),)
    h, u, v = [sum(b @ a for a, b in group) for group in (hp, cp, lp)]
    moments = torch.tensor([1.75, -.4, .32], dtype=torch.float64)
    row = measured(x, fi.Delta(hp, cp, lp), moments)
    p, q = x @ (h + u).T, prev @ v.T
    host, module = x @ h.T, x @ u.T + q
    def dot(a, b):
        return float((a * b).sum(-1).mean())
    for key, val in {"U": dot(p, p), "V": dot(q, q), "C": 2*dot(p, q), "E": dot(p+q, p+q),
                     "E_host": dot(host, host), "E_shared": dot(module, module),
                     "C_host_shared": 2*dot(host, module)}.items():
        assert math.isclose(row[key], val, rel_tol=1.e-12)
    gram = torch.stack([((h+u)**2).sum(), ((h+u)*v).sum(), (v**2).sum()])
    panel = torch.stack([(x*x).mean(), (x*prev).mean(), (prev*prev).mean()])
    assert row["train"] == pytest.approx(float(gram @ (moments * torch.tensor([1., 2., 1.]))))
    assert row["joint"] == pytest.approx(float(gram @ (panel * torch.tensor([1., 2., 1.]))))
    assert row["block"] == pytest.approx(float(gram @ (panel * torch.tensor([1., 0., 1.]))))
    assert row["E"] == pytest.approx(row["E_host"] + row["E_shared"] + row["C_host_shared"])


def test_zero_and_destructive_interference_keep_denominators_honest():
    unit = factors([[1]], [[1]])
    neg = factors([[1]], [[-1]])
    x = torch.ones(4, 2, 1)
    g = torch.tensor([1., .5, .5])
    row = measured(x, fi.Delta((unit,), (neg,), ()), g)
    assert row["E"] == row["V"] == row["C"] == 0
    assert row["host_interaction"] == -1 and row["host_fraction"] == .5
    assert row["lag_fraction"] is None and row["err_joint"] is None
    single = measured(x, fi.Delta((unit,), (), ()), g)
    assert single["host_fraction"] == 1 and single["host_interaction"] == 0
    assert single["V"] == single["C"] == single["lag_interaction"] == 0
    assert single["joint"] == single["block"] == 1
    missing = fi.summary([row, single])
    assert missing["missing"] == 1 and missing["tie"] == 1
    assert missing["lag_fraction"] == missing["err_joint"] == 0
    assert missing["rho_joint"] == pytest.approx(1.)
    assert fi.summary([row, row])["rho_train"] is None


def test_interference_denominator_survives_complete_lag_cancellation():
    x = torch.tensor([[[1., 0.], [0., 1.]]])
    unit = factors([[0., 1.]], [[1.]])
    neg = factors([[1., 0.]], [[-1.]])
    row = measured(x, fi.Delta((), (unit,), (neg,)), torch.tensor([1., 0., 1.]))
    assert row["E"] == 0 and row["lag_interaction"] == -1
    assert row["err_joint"] == .75 and row["err_train"] == 2.
    assert row["err_block"] == row["err_joint"]


def _states(host, shared=True):
    def ab(a, b):
        return {"a": torch.tensor([a], dtype=torch.float32),
                "b": torch.tensor([[b]], dtype=torch.float32)}
    def state(t):
        records = [ab([1, 0], 1), ab([0, 1], -1)][:t]
        if host == "sd_lora":
            layer = {"all":{"branches":[r | {"c": torch.tensor([float(t+i)])} for i,r in enumerate(records)]}}
        elif host == "inflora":
            layer = {"updates":[(b["a"], b["b"]) for b in records]}
        elif host == "lora":
            layer = {"all":{"branches":[ab([0, 1], t)]}}
        a = ab([t, 2], t)
        data = {"a":a["a"], "b0":a["b"], "b1":-a["b"]}
        return {"bank": {"p": layer} if host else None,
                "shared": {"layers": {"p":data} if shared else {}, "count":t}}
    return state(1), state(2)


@pytest.mark.parametrize("host,shared,expected", [(None,True,[0,0]), ("sd_lora",True,[1,-3]),
                                                   ("inflora",True,[0,-1]), ("lora",True,[0,1]),
                                                   ("sd_lora",False,[1,-3])])
def test_all_archived_branch_layouts(host, shared, expected):
    a, b = _states(host, shared)
    delta = fi.difference(a, b, "p", host)
    def dense(pair):
        return sum((u @ v for v,u in pair), torch.zeros(1,2,dtype=torch.float64))
    assert dense(delta.host).tolist() == [expected]
    assert dense(delta.current).tolist() == ([[3.,2.]] if shared else [[0.,0.]])
    assert dense(delta.previous).tolist() == ([[-3.,-2.]] if shared else [[0.,0.]])
    fi.check_dense(a, b, "p", host, delta)
    with pytest.raises((ValueError, AssertionError)):
        fi.check_dense(a, b, "p", host, fi.Delta(delta.host + (factors([[2,1]], [[5]]),),
                                                   delta.current, delta.previous))


@pytest.mark.parametrize("host", ["sd_lora","inflora"])
def test_frozen_directions_cannot_change_silently(host):
    a,b = _states(host)
    bad = deepcopy(b)
    if host == "sd_lora":
        bad["bank"]["p"]["all"]["branches"][0]["a"][0,0] *= 2.
    else:
        bad["bank"]["p"]["updates"][0][1][0,0] *= 2.
    with pytest.raises(ValueError):
        fi.difference(a,bad,"p",host)


def test_inflora_switch_with_no_new_direction_and_changed_lag():
    a,b = _states("inflora")
    b["bank"]["p"]["updates"].pop()
    delta = fi.difference(a,b,"p","inflora")
    assert not delta.host and delta.current and delta.previous


def test_rank_ties_switch_weighting_and_undefined_spearman():
    assert fi.spearman([1.,1.,3.,4.],[1.,2.,3.,4.]) == pytest.approx(0.9486832980505138)
    assert fi.spearman([2.,2.],[1.,2.]) is None
    unit = factors([[1]], [[1]])
    good = measured(torch.ones(2,3,1), fi.Delta((), (unit,), (unit,)), torch.ones(3))
    even = measured(torch.ones(2,3,1), fi.Delta((unit,), (), ()), torch.ones(3))
    first, last = fi.summary([good]*4), fi.summary([even,even])
    avg = fi.average([first,last])
    assert avg["better"] == 4 and avg["tie"] == 2 and avg["worse"] == 0
    assert avg["err_block"] == pytest.approx(good["err_block"]/2)
    assert avg["rho_train"] is None and avg["n_rho_train"] == 0
    assert first["rho_block"] is None


def test_panel_slices_by_old_task_before_flattening_passes():
    x = torch.arange(40*3*4*2).reshape(40, 3, 4, 2)
    data = fi.old_prompts(x, 3, 1)
    assert data.shape == (16, 4, 2)
    assert torch.equal(data, x[:16,1])
    for t in (1, 6):
        with pytest.raises(ValueError):
            fi.old_prompts(x, t, 0)


def test_invalid_missing_and_stale_receipts_are_rejected(tmp_path):
    from looplora import run
    data, _ = _states("lora")
    path = tmp_path / "stage-1.pt"
    torch.save(data, path)
    item = {"task":"a", "count":1}
    row = {"stage":1, "statistics":item,"signature":"fixture", "sha256":run.dataset_hash(path)}
    run.write_json(tmp_path/"stage-1.json",row)
    loaded, digest = fi.read_stage(tmp_path, "fixture", 1, item)
    assert digest == row["sha256"] and loaded["shared"]["count"] == 1
    for signature, info in (("stale",item),("fixture",item | {"task":"b"})):
        with pytest.raises(ValueError):
            fi.read_stage(tmp_path, signature, 1, info)
    path.write_bytes(b"oops")
    with pytest.raises(ValueError):
        fi.read_stage(tmp_path, "fixture", 1, item)


def test_explicit_projection_order_is_lexicographic_tied_to_physical_names():
    assert fi.names("ouro")[0] == "core.0.q_proj"
    assert fi.names("ouro")[4] == "core.10.q_proj"
    assert fi.names("inkling")[0] == "core.10.q_proj"
    assert fi.names("inkling")[-1] == "core.9.v_proj"
    assert len(fi.names("inkling")) == 24 and len(fi.names("ouro")) == 48


def test_wrong_configuration_shape_and_nonfinite_data_stop():
    unit = factors([[1]], [[1]])
    for x in (torch.ones(2,2),torch.empty(0,2,1),torch.full((2,2,1), float("nan"))):
        with pytest.raises(ValueError):
            measured(x, fi.Delta((),(unit,),()), torch.ones(3))
    a,b = _states("inflora")
    b["shared"]["count"] = 3
    with pytest.raises(ValueError):
        fi.difference(a,b,"p","inflora")


def test_switch_result_columns_are_stable_and_gzip_is_deterministic():
    import gzip
    content = [{"label":"A","x":None},{"label":"B","x":.625}]
    assert fi.compressed_csv(content) == fi.compressed_csv(content)
    assert gzip.decompress(fi.compressed_csv(content)) == b"label,x\nA,\nB,0.625\n"
    with pytest.raises(ValueError):
        fi.compressed_csv([content[0],{"label":"B","bogus":4}])


def test_release_digest_binds_layer_data_and_raw_samples(tmp_path):
    archive = fi.read(fi.OUTPUT / "preflight.json")
    release = fi.read(fi.OUTPUT / f"release-{fi.digest(sorted(fi.ARMS))[:16]}.json")
    assert fi.verify_preflight(archive,release) == release["preflight"]
    case = archive["cases"]["ouro-trace"]["cases"]["lag"]
    previous = case["layer"]["hashes"]["native"]
    case["layer"]["hashes"]["native"] = "f"*64
    with pytest.raises(ValueError):
        fi.verify_preflight(archive,release)
    case["layer"]["hashes"]["native"] = previous
    case["steps"][0]["tokens"] += 1
    with pytest.raises(ValueError):
        fi.verify_preflight(archive,release)


def test_mismatched_batch_digest_never_compares_candidate_and_controls(monkeypatch):
    from experiments.shared_loop import report
    checks = []
    def fake(m, b, a):
        checks.append((m,b,a))
        return {"batch_order":"0" if a=="lag-lora" else "1"}
    monkeypatch.setattr(report, "inspect_training",fake)
    with pytest.raises(ValueError,match="batches"):
        fi.check_batch_order("inkling","trace",{})
    assert len(checks) == 5


def test_ouro_signatures_are_checked_before_local_measurement(monkeypatch):
    from experiments.shared_loop import report,runner
    seen = []
    monkeypatch.setattr(report,"inspect_training",lambda m,b,a:{"batch_order":"ok"})
    monkeypatch.setattr(runner,"verify_strict",lambda p:seen.append((p.parent.name,True)))
    monkeypatch.setattr(runner,"strict_start",lambda p,s,d:seen.append((p.parent.name,s,d)))
    release = {"plans":{f"ouro-trace-{a}":{"signature":a} for a in fi.ARMS}}
    assert fi.check_batch_order("ouro","trace",release) == "ok"
    assert set(seen) == {(a,True) for a in fi.ARMS} | {(a,a,fi.digest(release)) for a in fi.ARMS}


def test_exactly_permuted_latent_coordinates_have_no_energetic_drift():
    g = torch.Generator().manual_seed(1)
    a,b = torch.randn(5,7,generator=g)*.02, torch.randn(3,5,generator=g)*.02
    a[2:].zero_()
    b[:,2:].zero_()
    def archive(stage, indices):
        return {"bank":None, "shared":{"count":stage, "layers":{"p":{
            "a":a[indices], "b0":b[:,indices], "b1":torch.zeros_like(b)}}}}
    old,new = archive(1,[0,1,2,3,4]),archive(2,[1,0,2,3,4])
    maps = fi.check_dense(old,new,"p",None,fi.difference(old,new,"p",None))
    x = torch.randn(8,4,7,generator=g).bfloat16()
    row = fi.measure(x,maps,torch.ones(3))
    assert row["U"] == row["E"] == row["J00"] == 0
    assert row["err_joint"] is None


def test_authentic_small_drift_is_never_floored_to_zero():
    a,b = _states("lora")
    a,b = a,deepcopy(a)
    b["shared"]["count"] += 1
    for stage in (a,b):
        stage["shared"]["layers"]["p"]["b0"].zero_()
    b["shared"]["layers"]["p"]["b0"].add_(1e-18)
    maps = fi.check_dense(a,b,"p","lora",fi.difference(a,b,"p","lora"))
    row = fi.measure(torch.ones(2,3,2),maps,torch.ones(3))
    assert 0 < row["U"] < 1e-32 and row["err_joint"] is not None

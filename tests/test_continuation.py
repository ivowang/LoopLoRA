"""Lock the split and coverage of the frozen continuation study."""
import pytest


def test_pairs():
    from experiments.loop_continuation.generate import pairs, validate
    panel = pairs()
    assert len(panel) == 54
    assert set(panel) == {(k, i) for i in range(1, 10) for k in range(i, 11)}
    assert {i for k, i in panel if k == 10} == set(range(1, 10))
    validate(panel)
    for bad in (panel[:-1], panel + [panel[0]], [(10, 10)] + panel[1:]):
        with pytest.raises(ValueError):
            validate(bad)


def test_counts():
    from experiments.loop_continuation.generate import counts
    rows = {(1, 1): [1, 0, 1], (10, 1): [0, 1, 0]}
    assert counts(rows, n_tasks=1) == (2, 1)
    with pytest.raises(ValueError):
        counts({**rows, (10, 1): [0]}, n_tasks=1)


def test_competitors_and_mask():
    import numpy as np
    import torch
    from experiments.loop_continuation.positions import readout, eligible, sample_positions
    logits3 = torch.tensor([[0,1,2], [0,2,1], [1,1,0], [2,2,1], [1,2,0], [0,3,2]], dtype=torch.float)
    logits4 = torch.tensor([[0,3,2], [0,3,2], [0,3,1], [0,3,2], [2,2,0], [0,1,2]], dtype=torch.float)
    y = torch.tensor([1,1,1,1,1,2])
    x = readout(logits3, logits4, y)
    assert x["third_gap"].tolist() == [-1, 1, 0, 0, 1, -1]
    assert x["gap"].tolist() == [1, 1, 2, 1, 0, 1]
    assert x["c"][0] == 2 and x["c"][1] == 2 and x["c"][-1] == 1
    q = np.array([0,0,0,0,0,0])
    a = {k:v.numpy() for k,v in x.items()}
    repair, stable = eligible(q, a)
    assert repair.tolist() == [1,0,0,0,0,0]
    assert stable.tolist() == [0,1,0,0,0,0]
    q[-1] = 1
    assert eligible(q, a)[0].tolist() == [1,0,0,0,0,1]
    draw = sample_positions(q, np.array([1,1,0,1,0,0], bool), ["hello", "test"])
    assert draw.sum() == 1 and not draw[-1] and not draw[2]
    assert np.array_equal(draw, sample_positions(q, np.array([1,1,0,1,0,0],bool), ["hello", "test"]))


def test_ties_in_non_target_and_fixed_rival():
    import torch
    from experiments.loop_continuation.positions import readout
    y = torch.tensor([0,1])
    z3 = torch.tensor([[1.,2,2],[2.,1,0]])
    z4 = torch.tensor([[4.,1,0],[2.,3,1]])
    x = readout(z3, z4, y, torch.tensor([2,2]))
    assert x["tie3"].tolist() == [True,False]
    assert x["m"].tolist() == [4.,2.]
    assert x["gap"].tolist() == [3.,1.]
    assert x["rival"].tolist() == [1,0]


def test_token_alignment():
    from experiments.loop_continuation.positions import divergence
    assert divergence([3,4,0],[3,4,0]) == (3,-1)
    assert divergence([3,4,0],[3,0]) == (1,0)
    assert divergence([3,4,0],[3,4]) == (2,-1)
    assert divergence([3,4,0],[3,4,5,0]) == (2,5)


def test_loop_routing_and_interaction():
    import torch
    from types import SimpleNamespace
    from experiments.loop_continuation.routing import PerLoop
    backend = SimpleNamespace(step=0)
    layer = PerLoop(backend, None, "test")
    x = torch.tensor([[1.,2.]])
    old, new = torch.eye(2)*2, torch.eye(2)*3
    layer.select(old, new)
    with pytest.raises(ValueError):
        layer(x)

    def simulate(a,b):
        h=x
        layer.select(a,b)
        states=[]
        for backend.step in (1,2,3,4):
            h = layer(h)
            states.append(h.clone())
        return states

    oo,on,no,nn = (simulate(a,b) for a,b in ((old,old),(old,new),(new,old),(new,new)))
    assert all(torch.equal(a,b) for a,b in zip(oo[:3],on[:3]))
    assert torch.equal(on[-1],x*24)
    assert torch.equal(no[-1],x*54)
    assert torch.equal(nn[-1]-on[-1]-no[-1]+oo[-1],x*19)


def test_hybrid_matches_actual_four_calls():
    from types import SimpleNamespace
    import torch
    from experiments.loop_continuation.probe import read_batch
    class Fake:
        backend = SimpleNamespace(project=lambda x: x.float())
        broken = False

        def chain(self, batch, a, b):
            h = torch.tensor([[[0.,float(a),4.],[1.,3.,1.],[0.,0.,0.]]])
            return h, h + torch.tensor([0.,0.,float(b)]), h

        def finish(self, state, b):
            return state + torch.tensor([0.,0.,float(b) + int(self.broken)])

    fake = Fake()
    batch = SimpleNamespace(labels=torch.tensor([[-100,2,1]]))
    rows = read_batch(fake, batch, 1, 3, True)
    assert rows["oo"].tolist() == [4.,1.]
    assert rows["on"].tolist() == [[5.,0.],[6.,-1.]]
    assert rows["no"].tolist() == [[3.,1.],[2.,1.]]
    assert rows["nn"].tolist() == [[4.,0.],[4.,-1.]]
    fake.broken = True
    with pytest.raises(ValueError):
        read_batch(fake, batch, 1, 3, True)


def test_no_unauthorized_reentry():
    import numpy as np
    from experiments.loop_continuation.analysis import risk_set
    scores = np.array([[0,1,1,1], [1,0,1,1], [1,1,0,1], [1,1,1,0]] + [[1]*4]*6)
    risk, event = risk_set(scores, 1)
    assert np.flatnonzero(risk[0]).tolist() == [2,3]
    assert np.flatnonzero(event[0]).tolist() == [2]
    assert np.flatnonzero(risk[1]).tolist() == [3]
    assert np.flatnonzero(event[1]).tolist() == [3]
    assert not risk[2:].any()
    with pytest.raises(ValueError):
        risk_set(scores[:-1], 1)
    bad = scores.copy()
    bad[0,0] = 2
    with pytest.raises(ValueError):
        risk_set(bad, 1)


def test_top2_exact_and_tie_metadata():
    import torch
    from experiments.loop_continuation.positions import readout
    z3 = torch.tensor([[3.,2,2,0],[2.,1,0,3]])
    z4 = torch.tensor([[4.,2,2,0],[2.,3,1,4]])
    result = readout(z3, z4, torch.tensor([0,1]))
    assert result["third"].tolist() == [0,3]
    assert result["fourth"].tolist() == [0,3]
    assert result["tie_second3"].tolist() == [True,False]
    assert result["tie_second4"].tolist() == [True,False]
    assert result["second3"][1] == 0 and result["second4"][1] == 1


def mini_panel():
    """At exit all three answers pass. q0 is lost then recovered. q1 is lost only at the end."""
    import numpy as np
    arm, split, i = "lora-adam", "dev", 7
    # The second answer is an accepted alternate with an earlier reference deviation.
    meta = dict(length=np.array([2,2,2]), q=np.repeat(range(3),2), pos=np.tile([0,1],3),
                group=np.array([b"a",b"b",b"c"]), target=np.array([1,0]*3),
                passed=np.array([[1,1,1],[0,1,1],[1,1,1],[1,0,1]]),
                first=np.array([[2,0,2],[0,0,2],[2,0,2],[2,1,2]]),
                emitted=np.array([[-1,3,-1],[2,3,-1],[-1,3,-1],[-1,5,-1]]),
                c=np.array([2,1,3,4,2,1]),rival=np.array([3,1,3,5,2,1]),
                gap=np.full(6,3.),third_gap=np.array([-1,2,3,-2,2,4]),
                oo=np.array([4.,3,3,5,3,3]), tie3=np.zeros(6,bool),tie4=np.zeros(6,bool),
                tie_rival=np.zeros(6,bool), repair=np.array([1,0,0,1,0,0],bool),
                stable=np.array([0,1,1,0,1,1],bool), pick=np.array([1,0,0,1,0,0],bool))
    meta["fourth"] = meta["target"].copy()
    for key in ("on","no","nn","on_gap","no_gap","now_gap","now_third"):
        meta[key] = np.broadcast_to(np.arange(1.,4.)[:,None],(3,6)).copy()
    meta["new_fourth"] = np.tile(meta["target"],(3,1))
    meta["new_fourth"][0,0] = 2
    meta["current_c"] = np.ones((3,6),bool)
    meta["now_tie4"] = np.zeros((3,6),bool)
    return arm,split,i,meta


def test_compact_and_forecast_inputs():
    from experiments.loop_continuation.analysis import compact, build_forecasts
    arm,split,i,raw = mini_panel()
    data = compact(i, raw)
    assert not {"target","emitted","c","rival","new_fourth"}.intersection(data)
    records = build_forecasts(arm, split, i, data)
    assert len(records) == 2
    assert [(x["q"],x["k"],x["y"],x["reachable"]) for x in records] == [(1,8,0,0),(1,9,1,0)]
    assert records[1]["on"] == 2 and records[1]["nn"] == 2
    assert records[0]["eos"] == 1 and records[0]["group"] == "b"
    assert records[0]["oo"] == 5
    del data["passed"]
    import pytest
    with pytest.raises((KeyError,ValueError)):
        build_forecasts(arm, split, i, data)


def test_coverage_of_actual_losses_and_matched_controls():
    from experiments.loop_continuation.analysis import compact, coverage, match
    arm,split,i,raw = mini_panel()
    data = compact(i, raw)
    stats = coverage(i,data,"first")
    assert stats["lost"] == stats["at_repair"] == stats["at_pick"] == 2
    assert stats["return_c"] == stats["return_rival"] == 1
    assert stats["old_differs"] == 1
    final = coverage(i,data,"final")
    assert final["lost"] == final["return_rival"] == 1 and final["return_c"] == 0
    controls = match(i, data, "first")
    assert controls["mass"] == 1 and controls["repair_hits"] == 1 and controls["stable_hits"] == 0


def test_current_rival_includes_all_tied_top_alternatives():
    from types import SimpleNamespace
    import torch
    from experiments.loop_continuation.probe import read_batch
    old = torch.tensor([[[5.,4.,1.,1.],[0.,0.,0.,0.]]])
    later = torch.tensor([[[5.,4.,4.,4.],[0.,0.,0.,0.]]])
    class Fake:
        backend = SimpleNamespace(project=lambda x: x)
        def chain(self, batch, a, b):
            return old, old if b==1 else later, None
        def finish(self, state, b):
            return old if b==1 else later
    batch = SimpleNamespace(labels=torch.tensor([[-100,0]]))
    values = read_batch(Fake(),batch,1,2,True)
    assert values["current_c"][0,0] and values["new_tie_second4"][0,0]

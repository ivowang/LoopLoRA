import itertools

import pytest
import torch

from experiments.shared_loop import rollback as rb


def state(i, coeffs=None, both=True):
    raw = {"a":torch.tensor([[2.]]),"b0":torch.tensor([[i*1.]]),"b1":torch.tensor([[3.*i]])}
    shared = {"count":i,"layers":{"p":raw} if both else {}}
    if coeffs is not None:
        branches = [{"a":torch.ones(1,1),"b":torch.tensor([[float(j+1)]]),"c":torch.tensor([float(c)])}
                    for j,c in enumerate(coeffs)]
        bank = {"p":{"all":{"branches":branches}}}
    else:
        bank = {"p":{"updates":[(torch.ones(1,1),torch.tensor([[float(j+1)]])) for j in range(i)]}}
    return {"shared":shared,"bank":bank}


def test_nested_sd_factorial_is_complete_and_does_not_modify_either_endpoint():
    left,right = state(2,[1,2]),state(3,[3,4,5])
    out = rb.variants("lag-sd-lora",3,3,left,right)
    assert tuple(out) == rb.labels("lag-sd-lora",3,3)
    for i,j,k in itertools.product(range(2),repeat=3):
        h,m,_ = out[f"{i}{j}{k}"]
        assert rb.sd.amplitudes(h) == ([3,4] if i else [1,2])+[5*j]
        assert m["count"] == 2+k
    assert rb.sd.amplitudes(out["no_host"][0]) == [0,0,0]
    assert rb.sd.amplitudes(out["replay"][0]) == [1,2]
    assert rb.sd.amplitudes(right["bank"]) == [3,4,5]
    assert [(k,out[k][1]["layers"]["p"]["b0"].item(),out[k][1]["layers"]["p"]["b1"].item())
            for k in ("no_shared","no_previous","111")] == [("no_shared",0,0),("no_previous",3,0),("111",3,9)]
    left["bank"]["p"]["all"]["branches"][0]["b"].add_(.1)
    with pytest.raises(ValueError):
        rb.variants("lag-sd-lora",3,3,left,right)


def test_protect_and_single_host_rollback_have_distinct_semantics():
    a,b = state(1,[.3],False),state(2,[.1,.4],False)
    values = rb.variants("protect-sd-lora",2,5,a,b)
    assert tuple(values) == rb.labels("protect-sd-lora",2,5)
    assert rb.sd.amplitudes(values["10"][0]) == pytest.approx([.1,0])
    assert rb.sd.amplitudes(values["01"][0]) == pytest.approx([.3,.4])
    old,new = state(1),state(2)
    v = rb.variants("lag-inflora",2,2,old,new)
    assert v["01"][0] is old["bank"] and v["01"][1] is new["shared"]
    assert v["10"][0] is new["bank"] and v["10"][1] is old["shared"]
    assert all(not b.count_nonzero() for _,b in v["no_host"][0]["p"]["updates"])
    assert all(b.count_nonzero() for _,b in new["bank"]["p"]["updates"])
    old,new = state(1,[3]),state(2,[5])
    v = rb.variants("lag-lora",2,2,old,new)
    assert not v["no_host"][0]["p"]["all"]["branches"][0]["b"].count_nonzero()
    assert new["bank"]["p"]["all"]["branches"][0]["b"].count_nonzero()


def test_independent_lag_and_correct_total_generation_counts():
    item = state(8)
    item["bank"] = None
    v = rb.variants("lag",8,8,None,item)
    assert tuple(v) == ("full","no_previous","replay")
    assert v["full"][1] is item["shared"] and v["replay"][1] is item["shared"]
    with pytest.raises(ValueError):
        rb.variants("lag",7,8,None,item)
    with pytest.raises(ValueError):
        rb.variants("lag-lora",2,8,state(1,[2]),state(3,[4]))
    # Two stages used as representatives of non-final and final switches.
    counted = lambda i:sum(len(rb.labels(a,i,8))-1 for a in rb.ARMS if i==8 or a!="lag")
    assert counted(2) == 20 and counted(8) == 31
    assert counted(2)*11134+(counted(8)-counted(2))*2218 == 247078


def test_replay_and_successive_stage_overlap_need_exact_answers():
    out = {"00":{"one":[1,2],"two":[5]},"replay":{"one":[1,2],"two":[5]},"11":{}}
    previous = {"one":[1,2]}
    rb.replay_check(out,"00",previous,["one","two"])
    for case in ({"00":{"one":[1,2]}},{"replay":{"one":[1,3],"two":[5]}}):
        with pytest.raises(ValueError):
            rb.replay_check(out | case,"00",previous,["one","two"])
    with pytest.raises(ValueError):
        rb.replay_check(out,"00",{"one":[1,3]},["one","two"])
    with pytest.raises(ValueError):
        rb.replay_check(out,"00",{"two":[5]},["one","two"])


def test_combinatorial_credits_recover_grouped_and_individual_effects():
    from experiments.shared_loop.rollback_report import credits
    cells = {f"{a}{b}{s}":1.+a-2*b+3*s+6*a*b*s for a,b,s in itertools.product(range(2),repeat=3)}
    row = credits("lag-sd-lora",cells)
    assert row["net"] == 8
    assert (row["host"],row["shared"],row["interaction"]) == pytest.approx((2,6,6))
    assert (row["old_amplitude"],row["new_direction"],row["shared_three"]) == pytest.approx((3,0,5))
    assert (row["remove_host_update"],row["remove_shared_update"]) == (5,9)
    controls = {"00":4.,"01":7.,"10":6.,"11":8.}
    res = credits("protect-sd-lora",controls)
    assert res["net"] == res["host"] == 4 and res["shared"] is None
    assert (res["old_amplitude"],res["new_direction"]) == pytest.approx((1.5,2.5))
    for arm in ("lag-lora","lag-inflora"):
        r = credits(arm,controls)
        assert (r["net"],r["host"],r["shared"],r["interaction"]) == pytest.approx((4,1.5,2.5,-1))
    for bad in ({},cells | {"010":float('nan')},{"00":1., "01":3., "11":0.}):
        with pytest.raises(ValueError):
            credits("lag-sd-lora",bad)


def test_endpoint_intervals_weight_tasks_equally_and_preserve_joint_pairs():
    import numpy as np
    from experiments.shared_loop.rollback_report import endpoint
    cases = {"a":np.array([[100,20],[100,20],[100,20]]),"b":np.array([[10,65]])}
    row = endpoint(cases,"no_host")
    assert row["full"] == 55 and row["removed"] == 42.5
    assert row["loss"] == row["lower"] == row["upper"] == 12.5
    assert row["old"] == 80 and row["last"] == -55
    row = endpoint({"a":np.array([[100,100],[0,0]]),"b":np.array([[10,10]])},"no_shared")
    assert row["loss"] == row["lower"] == row["upper"] == 0.
    for err in ({"a":np.array([[1,2]])},cases | {"b":np.array([[1,2,3]])}):
        with pytest.raises(ValueError):
            endpoint(err,"no_previous")


def test_strict_per_task_logging_omits_text_credentials_and_empty_numeric_records():
    from experiments.shared_loop.rollback_tracking import points
    rows = [{"stage":2,"part":"current","arm":"lag-lora","trained":"secret_a","host":2.,
             "model":"ouro","bench":"trace","shared":"","net":1.5}]
    ends = [{"removal":"no_shared","arm":"lag-lora","loss":2.5,"model":"ouro",
             "bench":"trace","text_changed":80.}]
    data = points(rows,ends,8)
    assert data == {"switch-2":{"lag_lora/current/host":2.,"lag_lora/current/net":1.5},
                    "end-8":{"lag_lora/no_shared/loss":2.5,"lag_lora/no_shared/text_changed":80.}}
    for bad in (rows*2,[rows[0]|{"net":float("nan")}],[rows[0]|{"net":"text"}]):
        with pytest.raises(ValueError):
            points(bad,ends,8)


def test_primitive_grade_requires_prefix_and_order():
    from types import SimpleNamespace
    from experiments.shared_loop.rollback_report import grade
    rec = {"id":"a","prefix_sha256":"f"*64}
    batch = SimpleNamespace(rows=[{"id":"a","target":"A"}],receipts=[rec])
    tok = SimpleNamespace(decode=lambda ids,**kw:"A")
    generation = rec | {"prediction":"A","token_ids":[5],"finish_reason":"stop"}
    base = {"C-STANCE":[generation]}
    out = {"full":base,"replay":base,"no_previous":base}
    _,_,score,diff = grade(batch,"C-STANCE",out,tok,"lag")
    assert score == {"full":100,"no_previous":100}
    assert diff == {"full":0,"no_previous":0}
    out["no_previous"] = {"C-STANCE":[generation | {"id":"b"}]}
    with pytest.raises(ValueError):
        grade(batch,"C-STANCE",out,tok,"lag")


def test_queue_only_targets_the_actual_twenty_treatments_and_local_gpus():
    from experiments.shared_loop import rollback_runner as rr
    assert set(rr.r.GPU_IDS) == {0,1,2,3}
    joblist = rr.jobs()
    assert len(joblist) == len(set(joblist)) == 20
    for job in joblist:
        assert job.arm in rb.ARMS and job.kind == "run"
        assert job.tag == f"{job.model}-{job.bench}-{job.arm}-run"


def test_missing_calls_and_incorrect_projection_counts_fail():
    from types import SimpleNamespace
    group = SimpleNamespace(rows=[{},{}])
    for m,width in (("ouro",48),("inkling",24)):
        calls = dict(tokens=3,forwards=1,projections=width)
        rb.verify_counts(m,"lag-lora",group,calls)
        rb.verify_counts(m,"protect-sd-lora",group,{})
        for invalid in ({},calls|{"projections":36},calls|{"tokens":1},calls|{"forwards":0}):
            with pytest.raises(ValueError):
                rb.verify_counts(m,"lag",group,invalid)
        with pytest.raises(ValueError):
            rb.verify_counts(m,"protect-sd-lora",group,calls)


def test_regrade_verifies_replay_evidence_per_stage():
    from types import SimpleNamespace
    from copy import deepcopy
    binding = {"arm":"lag-sd-lora","model":"inkling","order":["a","b","c"],
               "folded":{"1":"before","2":"after"},"base_qv":"base"}
    panel = {k:SimpleNamespace(rows=[{}]) for k in binding["order"][:2]}
    common = {"a":[{"id":11}],"b":[{"id":22}]}
    sample = {"signature":rb.p.digest(binding),"stage":2,"task":"b","seconds":1,
              "proofs":{},"outputs":{}}
    for label,(_,s,source) in rb.variants("lag-sd-lora",2,3,state(1,[1]),state(2,[2,3])).items():
        weights = {"entry":"before","end":"after","hybrid":"intermediate"}[source]
        sample["proofs"][label] = dict(host=source,qv=weights,shared=s["count"],
            calls={k:dict(forwards=1,projections=24,tokens=2) for k in panel})
        sample["outputs"][label] = deepcopy(common)
    previous = {"a":common["a"]}
    sample["payload_sha256"] = rb.p.digest(sample)
    assert rb.check_stage(sample,binding,2,panel,previous) == common
    for k,x in (("host","entry"),("qv","bad"),("calls",{})):
        bad = deepcopy(sample)
        bad["proofs"]["111"][k] = x
        bad.pop("payload_sha256")
        bad["payload_sha256"] = rb.p.digest(bad)
        with pytest.raises(ValueError):
            rb.check_stage(bad,binding,2,panel,previous)
    for change in ({"stage":3},{"task":"z"},{"signature":"bad"},{"seconds":-1}):
        with pytest.raises(ValueError):
            rb.check_stage(sample|change,binding,2,panel,previous)
    tampered = deepcopy(sample)
    tampered["outputs"]["010"]["b"][0]["id"] = 33
    with pytest.raises(ValueError,match="payload"):
        rb.check_stage(tampered,binding,2,panel,previous)
    for key in ("010","111","replay"):
        bad = deepcopy(sample)
        del bad["outputs"][key]["a"]
        with pytest.raises(ValueError):
            rb.check_stage(bad,binding,2,panel,previous)


def test_paired_decomposition_reconstructs_arbitrary_scores_in_either_order():
    import numpy as np
    from experiments.shared_loop.rollback_report import credits, average
    rng = np.random.default_rng(111)
    for arm in rb.ARMS:
        if arm == "lag":
            continue
        keys = rb.labels(arm,2,3)[:-1]
        rows = [credits(arm,dict(zip(reversed(keys),rng.uniform(0,100,len(keys)),strict=True))) for _ in range(20)]
        mean = average(rows)
        for r in [*rows,mean]:
            assert r["net"] == pytest.approx(r["end"] - r["entry"])
            assert r["net"] == pytest.approx(r["host"] + (r["shared"] or 0.))
            if arm in rb.SD:
                assert r["net"] == pytest.approx(r["old_amplitude"]+r["new_direction"]+(r["shared_three"] or 0.))


def test_swanlab_requires_all_keys_even_at_one_missing_stage():
    from experiments.shared_loop import rollback_tracking as rt
    from experiments.shared_loop.rollback_report import credits
    rows,ends = [],[]
    for arm in rb.ARMS:
        if arm != "lag":
            for stage in range(2,9):
                for group in ("earlier","current"):
                    cells = dict.fromkeys(rb.labels(arm,2,3)[:-1],45.)
                    rows.append({"arm":arm,"stage":stage,"part":group} | credits(arm,cells))
        if arm != "protect-sd-lora":
            for key in (("no_previous",) if arm=="lag" else rb.FINAL):
                fields = ("full","removed","loss","lower","upper","old","last","text_changed")
                ends.append({"arm":arm,"removal":key} | dict.fromkeys(fields,2.))
    stream = rt.points(rows,ends,8)
    assert sum(map(len,stream.values())) == 570
    rt.verify_keys(stream,8)
    rows[0]["net"] = ""
    with pytest.raises(ValueError):
        rt.verify_keys(rt.points(rows,ends,8),8)
    rows[0]["net"] = 0
    ends[0]["upper"] = ""
    with pytest.raises(ValueError):
        rt.verify_keys(rt.points(rows,ends,8),8)


def test_diagnostics_need_the_last_successful_formal_release(tmp_path):
    from experiments.shared_loop.rollback_runner import confirm_formal
    path = tmp_path/"formal.log"
    entry = "stamp release abc\n"
    ok = f"stamp complete formal {list(rb.ARMS)!r}\n"
    path.write_text(entry+"stamp start 2 job 123\n"+ok)
    confirm_formal(path,"abc",rb.ARMS)
    for bad in (entry,ok,entry+ok+entry,entry+ok+"traceback",entry+ok.replace("lag-lora","lag"),
                entry.replace("abc","def")+ok,entry+ok.replace("formal","preflight")):
        path.write_text(bad)
        with pytest.raises(ValueError):
            confirm_formal(path,"abc",rb.ARMS)

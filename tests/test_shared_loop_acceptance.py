from copy import deepcopy

import pytest

from experiments.shared_loop.protocol import digest


def example():
    packed = [[1, 2], "stop"]
    reload = dict(original=[packed]*4, replay=[packed]*4, single=[packed], alternate=[packed]*4, single_match=True)
    rank = list(range(10))
    row = {"tokens":[0]*8, "top":[rank]*8, "gaps":[0.]*8}
    v = dict(tokens=[row["tokens"]]*64, ranks=[row["top"]]*64,
             calls={"projections":48, "forwards":10, "tokens":1500})
    d = dict(reload=reload, records={"trained":v})
    h = dict(passed=True, first_token_rank_cosine=None, records={"trained":[row]*64}, decode_sha256=digest(d),
             summary={"trained":dict(n=512, top1=512, top10=512, outside_top10=0, max_gap=0., mean_gap=0.)})
    return h,d


@pytest.mark.parametrize("field", ["tampered","tokens","short","counts","gap","empty","duplicated","calls","alternate"])
def test_signed_raw_checks_fail_closed(field):
    from experiments.shared_loop.acceptance import raw
    h,d = example()
    assert raw("ouro", "trace", "lag-lora", h, d) == ()
    if field == "tampered":
        h["passed"] = False
    elif field == "tokens":
        h["records"]["trained"][0] = deepcopy(h["records"]["trained"][0])
        h["records"]["trained"][0]["tokens"][0] = 4
    elif field == "short":
        h["records"]["trained"][0]["gaps"].pop()
    elif field == "counts":
        h["summary"]["trained"]["top1"] -= 1
    elif field == "gap":
        h["records"]["trained"][0]["gaps"][0] = float("nan")
    elif field == "empty":
        h["records"]["trained"].clear()
    elif field == "duplicated":
        d["reload"]["original"][-1] = [[1,3],"stop"]
        d["reload"]["replay"] = d["reload"]["original"]
    elif field == "alternate":
        d["reload"]["alternate"][-1] = [[1,3],"stop"]
    else:
        d["records"]["trained"]["calls"]["tokens"] = 0
    h["decode_sha256"] = digest(d)
    with pytest.raises(ValueError):
        raw("ouro", "trace", "lag-lora", h, d)


def test_paired_gap_alarms_are_not_declared_passed():
    from experiments.shared_loop.acceptance import raw
    from experiments.shared_loop.probe import checks
    h,d = example()
    h["records"]["trained"][0] = deepcopy(h["records"]["trained"][0])
    r = h["records"]["trained"][0]
    r["gaps"][1] = 1.3
    r["top"][1] = [1, 0] + list(range(2,10))
    h["summary"]["trained"] = checks(h["records"]["trained"])
    h["passed"] = False
    assert raw("ouro","trace","lag-lora", h,d) == ("gap",)
    h["passed"] = True
    with pytest.raises(ValueError):
        raw("ouro", "trace", "lag-lora", h, d)


def test_draft_never_approves_its_own_findings(tmp_path,monkeypatch):
    from experiments.shared_loop import acceptance
    from looplora.run import write_json
    folder = tmp_path / "preflight/ouro/trace/lag-lora"
    folder.mkdir(parents=True)
    for name in ("probe","decode"):
        write_json(folder/f"{name}.json",{})
    monkeypatch.setattr(acceptance,"ROOT",tmp_path)
    proof = dict(raw="a"*64, alerts=["gap"], gap="b"*64)
    monkeypatch.setattr(acceptance,"evidence",lambda *args:proof.copy())
    key = "ouro-trace-lag-lora"
    proposed = acceptance.draft(["lag-lora"],[("ouro","trace")])
    assert proposed[key]["accepted"] is False and not proposed[key]["finding"]
    signed = tmp_path/"preflight/reviews.json"
    assert not signed.exists()
    write_json(signed,proposed)
    with pytest.raises(ValueError):
        acceptance.close("ouro","trace","lag-lora",{}, {})
    proposed[key].update(accepted=True,finding="reason",reviewer="independent")
    write_json(signed,proposed)
    assert "review" in acceptance.close("ouro","trace","lag-lora",{}, {})
    proof["gap"] = "c"*64
    with pytest.raises(ValueError):
        acceptance.close("ouro","trace","lag-lora",{}, {})


@pytest.mark.parametrize("block",["none","at_eos","before_stop","wrong_replay","not_replayed","not_stop","other_gap","disagree_eos"])
def test_post_eos_alarm_requires_confirmed_termination_and_preserves_failure(block,monkeypatch):
    monkeypatch.setattr("experiments.shared_loop.acceptance.eos_ids", lambda model:{0})
    from experiments.shared_loop.acceptance import raw
    from experiments.shared_loop.probe import checks
    h,d = example()
    h["passed"] = False
    h["records"]["trained"] = [deepcopy(x) for x in h["records"]["trained"]]
    index = 8 if block=="not_replayed" else 63
    row = h["records"]["trained"][index]
    j = 0 if block=="at_eos" else 1
    row["top"] = [list(range(10)) for _ in range(8)]
    row["top"][j] = list(range(1,11))
    row["gaps"][j] = 2.75
    if block=="before_stop":
        row["tokens"][:2] = [1,1]
        row["top"][1] = list(range(2,12))
        d["records"]["trained"]["tokens"][index] = row["tokens"]
        d["records"]["trained"]["ranks"][index] = [[1,0,*range(2,10)]]*2 + [list(range(10))]*6
    if block=="disagree_eos":
        row["top"][0] = [1,0,*range(2,10)]
    if block=="other_gap":
        row["gaps"][0] = 1.25
    d["reload"]["original"][2] = [[2] if block=="wrong_replay" else [0],
                                    "length" if block=="not_stop" else "stop"]
    d["reload"]["replay"] = deepcopy(d["reload"]["original"])
    h["summary"]["trained"] = checks(h["records"]["trained"])
    h["decode_sha256"] = digest(d)
    if block=="none":
        assert raw("ouro","trace","lag-inflora", h,d) == ("gap","post_eos_top10")
        h["passed"] = True
    with pytest.raises(ValueError):
        raw("ouro","trace","lag-inflora", h,d)

import torch
import pytest
from looplora.shared_loop.runtime import Branch


def test_audit_tracks_physical_layer_and_catches_cache_shift():
    from experiments.shared_loop.layer_probe import Witness
    branch = Branch(16, 4, 3, "lag", 11, "cpu")
    with torch.no_grad():
        branch.b0.fill_(.125)
        branch.b1.fill_(-.25)
        a, b = torch.randn(2, 16), torch.randn(2, 16)
        for shift in (False, True):
            collector = Witness({"q": branch}, 2, 2)
            with collector:
                collector.begin([0, 1], [1, 0], "cpu")
                _, u = branch(a, None)
                branch(b, u.flip(0) if shift else u)
            if shift:
                with pytest.raises(ValueError):
                    collector.result()
            else:
                z, count = collector.result()
                assert count == 4
                assert z.shape == (2, 1, 2, 3)
                assert torch.equal(z[:, 0, 0], u.flip(0))


def test_comparison_sensitive_to_inverted_response_and_token_permutation():
    from experiments.shared_loop.layer_probe import compare, qualify
    rng = torch.Generator().manual_seed(412)
    def random(*shape):
        return torch.randn(shape, generator=rng)
    base = random(20, 100)
    shift = random(20, 100)
    evidence = {}
    for name, d in (("zero", 0.), ("nonzero", .2), ("stress", 1.6), ("trained", .5)):
        evidence[name] = {"z": random(20, 3, 2, 5), "x":random(20, 3, 2, 16),
                          "logits": base + d*shift, "checks": 120, "factors":name}
    data = compare(evidence, evidence)
    assert qualify(data)
    for key, wrong in (("logits", base - 1.6*shift), ("z", evidence["stress"]["z"].flip(0))):
        broken = evidence | {"stress": evidence["stress"] | {key: wrong}}
        assert not qualify(compare(evidence, broken))
    with pytest.raises(ValueError):
        compare(evidence, {"zero": evidence["zero"]})


def test_failing_first_token_rank_cannot_excuse_other_failures():
    from experiments.shared_loop.layer_probe import rank_only
    summary = {k: {"outside_top10":0, "top1":94, "n":100, "max_gap":.5}
               for k in ("zero", "nonzero", "trained")}
    record = {"summary":summary, "passed":False, "first_token_rank_cosine":.05}
    assert rank_only(record)
    for key, value in (("outside_top10", 1), ("top1", 84), ("max_gap", 1.01)):
        assert not rank_only(record | {"summary": summary | {"zero":summary["zero"] | {key:value}}})


def test_witness_validates_effective_linear_output_including_the_writeback():
    from types import SimpleNamespace
    from experiments.shared_loop.layer_probe import Witness
    x = torch.randn(3, 8)
    with torch.no_grad():
        for mode in ("missing", "shifted", "good"):
            target = torch.nn.Linear(8, 4, bias=False)
            branch = Branch(8, 4, 3, "lag", 11, "cpu")
            branch.b0.fill_(.25)
            def apply(_, args, output):
                delta, _z = branch(args[0].flip(0) if mode == "shifted" else args[0], None)
                return output if mode == "missing" else output + delta
            target.register_forward_hook(apply)
            descriptor = SimpleNamespace(name="q", parent=SimpleNamespace(q=target), attribute="q")
            with Witness({"q":branch}, 1, 1) as w:
                w.watch_native([descriptor])
                w.begin([0], [2], "cpu")
                target(x)
            if mode == "good":
                assert w.result()[1] == 3
            else:
                with pytest.raises(ValueError):
                    w.result()

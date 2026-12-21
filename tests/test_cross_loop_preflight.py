"""Exercise parity gates on synthetic ragged batches without loading models."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

pf = import_module("experiments.cross-loop-prediction-seed11.preflight")


class Synthetic:
    def __init__(self, model):
        self.config = SimpleNamespace(
            model=model, max_length=2048, vllm_max_num_batched_tokens=8192, vllm_max_num_seqs=128
        )
        scheduler = SimpleNamespace(
            enable_chunked_prefill=True, max_num_batched_tokens=8192, max_num_seqs=128
        )
        self.backend = SimpleNamespace(
            weights="test",
            engine=SimpleNamespace(
                llm_engine=SimpleNamespace(vllm_config=SimpleNamespace(scheduler_config=scheduler))
            ),
        )
        self.calls = []
        self.visits = []
        self.probe = None
        self.offset = 0.0
        self.drift = 0.0

    def anchor(self, bank):
        self.visits.append(bank)
        self.offset = 0.3 if bank == "end" else 0.0
        self.probe = None

    def set_probe(self, probe, alpha):
        self.probe = probe
        assert alpha == (0.0 if probe is None else 0.5)

    def logprobs(self, sequences):
        self.calls.append((self.probe, list(map(len, sequences))))
        return [[-t / 100 - (self.probe or 0.0) + self.offset for t in s[1:]] for s in sequences]

    def sample_logprobs(self, prompts, steps=6):
        assert self.probe == 0.1
        return [(s + [12] * steps, [-0.22] + [-0.22 + self.drift] * (steps - 1)) for s in prompts]


def inputs():
    sequences, n = [[3] * 1024, [2, 5, 8, 1], [1, 4, 2]], [2, 1, 2]
    bank = {"diff": 0.2, "all": 0.3, "paired": 0.1}
    ref = {
        name: [[-t / 100 - offset for t in s[-k:]] for s, k in zip(sequences, n, strict=True)]
        for name, offset in (bank | {"zero": 0.0}).items()
    }
    return bank, dict(sequences=sequences, n=n, reference=ref, alpha=0.5, probes="abc")


@pytest.mark.parametrize("model", ["ouro", "inkling"])
def test_preflight_checks_ragged_targets_reload_reorder_and_cached_decode(model):
    engine = Synthetic(model)
    bank, data = inputs()
    metrics = pf.check(engine, data, bank)
    assert list(metrics["reference"]) == ["zero", "diff", "all", "paired"]
    assert set(metrics["reload"]) == {"zero", "paired"}
    assert metrics["reference"]["diff"]["tokens"] == sum(data["n"])
    assert metrics["response"]["paired"]["max"] == pytest.approx(0.1)
    assert metrics["cached"]["max"] < 1e-8
    probes = [probe for probe, _ in engine.calls]
    assert any(probes[i : i + 3] == [0.1, None, 0.1] for i in range(len(probes)))
    assert any(lens[:3] == [3, 4, 1024] for _, lens in engine.calls)
    big = [lens for _, lens in engine.calls if sum(lens) > 8192]
    assert len(big) == 1 and sum(big[0][:-1]) < 8192
    assert metrics["chunked"]["input_tokens"] > 8192


@pytest.mark.parametrize("model,offset", [("inkling", 0.201), ("ouro", 0.501)])
def test_a_single_failing_condition_is_never_pooled(model, offset):
    engine = Synthetic(model)
    bank, data = inputs()
    data["reference"]["diff"] = [[x + offset for x in row] for row in data["reference"]["diff"]]
    with pytest.raises(ValueError, match="diff"):
        pf.check(engine, data, bank)


def test_no_response_and_bad_reload_and_cache_fail_independently():
    bank, data = inputs()
    with pytest.raises(ValueError, match="paired"):
        pf.check(Synthetic("ouro"), data, bank | {"paired": 0.0})
    engine = Synthetic("inkling")
    engine.drift = 0.15
    with pytest.raises(ValueError, match="cached"):
        pf.check(engine, data, bank)

    class Stale(Synthetic):
        def set_probe(self, probe, alpha):
            super().set_probe(probe, alpha)
            if probe is None and self.calls:
                self.offset = 0.06

    with pytest.raises(ValueError, match="reload"):
        pf.check(Stale("ouro"), data, bank)


def test_invalid_token_lengths_and_nonfinite_values_fail():
    bank, data = inputs()
    for counts in ([0, 1, 2], [1024, 1, 2], [1, 2]):
        with pytest.raises(ValueError):
            pf.check(Synthetic("ouro"), data | {"n": counts}, bank)
    data["reference"]["all"][0][0] = float("nan")
    with pytest.raises(ValueError):
        pf.check(Synthetic("ouro"), data, bank)


def test_receipt_pins_probes_and_parity_without_serializing_prompts(monkeypatch, tmp_path):
    engine = Synthetic("ouro")
    bank, data = inputs()
    pair = SimpleNamespace(model="ouro", bench="trace", i=3, old="old", end="end", depth=4)
    info = {"sha256": "abc", "identity": {"old": "old-digest"}}
    monkeypatch.setattr(pf, "artifact", lambda *args: tmp_path)
    monkeypatch.setattr(pf, "inspect_worker", lambda *args: {})
    monkeypatch.setattr(pf, "cached_switch", lambda *args: {})
    monkeypatch.setattr(pf.probes, "load", lambda pair, smoke: (bank, info))
    monkeypatch.setattr(pf, "version", lambda name: "0.18.0")
    stress = tmp_path / "parity.json"
    pf.run.write_json(stress, data)
    seqs = pf.continuations.fixed(data, lambda p: 12)
    data = dict(
        data,
        sequences=seqs,
        n=[4] * len(seqs),
        stress=pf.inp.sha(stress),
        source=pf.sources("evaluate", "continuations"),
        reference={
            name: [[-0.12 - offset] * 4 for s in seqs] for name, offset in (bank | {"zero": 0.0}).items()
        },
    )
    path = tmp_path / "continuations.json"
    pf.run.write_json(path, data | {"probes": "wrong"})
    with pytest.raises(ValueError, match="probe"):
        pf.preflight(engine, pair)
    assert not (tmp_path / "preflight.json").exists()
    pf.run.write_json(path, data)
    pf.preflight(engine, pair)
    receipt = pf.inp.read(tmp_path / "preflight.json")
    assert engine.visits == ["old", "end", "old"]
    assert receipt["metrics"]["anchor_reload"]["paired"]["max"] == 0.0
    assert receipt["parity"] == pf.inp.sha(path)
    assert receipt["probes"] == "abc"
    assert set(receipt["source"]) >= {"preflight", "decode", "cache", "cache_ouro", "probes", "mechanism"}
    assert sorted(receipt["metrics"]["reference"]) == ["all", "diff", "paired", "zero"]
    assert not {"sequences", "prompts", "predictions", "text", "logprobs"}.intersection(receipt)
    assert "[3, 3, 3, 3" not in str(receipt)


def test_singletons_use_same_paired_probe_and_position():
    class Shifted(Synthetic):
        def logprobs(self, sequences):
            self.offset = 0.55 if len(sequences) == 1 else 0.0
            return super().logprobs(sequences)

    bank, data = inputs()
    with pytest.raises(ValueError, match="singleton"):
        pf.check(Shifted("ouro"), data, bank)


def test_limits_cover_maxima_even_when_mean_is_small():
    with pytest.raises(ValueError, match="inkling"):
        pf.compare("inkling", [[0.0] * 10], [[-0.81] + [0.0] * 9], pf.REFERENCE["inkling"])
    with pytest.raises(ValueError, match="cached"):
        pf.compare("cached", [[0.0] * 10], [[-0.36] + [0.0] * 9], pf.REPLAY["inkling"])
    assert pf.compare("reload", [[0.0]], [[0.05]], pf.RELOAD["ouro"])["max"] == 0.05


@pytest.mark.parametrize("capture,depth", [(True, 4), (False, 3)])
def test_worker_verifies_every_pass_and_factor_without_mutation(capture, depth):
    cache = import_module("experiments.cross-loop-prediction-seed11.cache")
    worker = SimpleNamespace(probes={name: cache.Branch(4, 3, depth, "cpu", capture) for name in ("q", "v")})
    states = {k: (torch.randn(8, 4), torch.randn(3, 8), torch.randn(8, 8), k == "q") for k in worker.probes}
    cache.replace(worker, states, 0.25)
    assert pf.worker_probe(worker, states, 0.25, depth)["visits"] == 2 * depth
    assert all(x.last is None and x.index == 0 for x in worker.probes.values())
    worker.probes["v"].r.zero_()
    with pytest.raises(ValueError, match="factor"):
        pf.worker_probe(worker, states, 0.25, depth)


@pytest.mark.parametrize("model", ["ouro", "inkling"])
def test_worker_fold_checks_original_and_reloaded_slices(tmp_path, model):
    from safetensors.torch import save_file

    sizes = (3, 2, 3, 1, 2, 2) if model == "inkling" else (3, 2, 2)
    weight = torch.zeros(sum(sizes), 4, dtype=torch.bfloat16)
    attn = SimpleNamespace(
        qkvr=SimpleNamespace(weight=weight),
        qkv_proj=SimpleNamespace(weight=weight),
        split_sizes=sizes,
        q_size=3,
        kv_size=2,
    )
    bank, original = {}, {}
    for target, ink, actual in (("q_proj", "wq_du", weight[:3]), ("v_proj", "wv_dv", weight[-2:])):
        path = (
            f"model.llm.layers.0.attn.{ink}.weight"
            if model == "inkling"
            else f"model.layers.0.self_attn.{target}.weight"
        )
        base = original[path] = torch.randn_like(actual)
        a, b = torch.randn(8, 4), torch.randn(len(actual), 8)
        bank[f"core.0.{target}"] = {"all": {"branches": [{"a": a, "b": b}]}}
        actual.copy_(base.float() + b @ a)
    weights = tmp_path / "base.safetensors"
    save_file(original, weights)
    worker = SimpleNamespace(
        probes=bank, model=SimpleNamespace(layers=[SimpleNamespace(attn=attn, self_attn=attn)])
    )
    assert pf.worker_fold(worker, weights, bank, model)["targets"] == 2
    weight[-1].fill_(100.0)
    with pytest.raises(ValueError, match="anchor fold"):
        pf.worker_fold(worker, weights, bank, model)


def test_cached_switch_gate_catches_stale_graph_and_wrong_restore():
    class Greedy:
        def __init__(self, stale=False, drift=False):
            self.stale = stale
            self.drift = drift
            self.calls = 0

        def set_probe(self, value, scale):
            self.value = value or 0
            self.calls += 1

        def sample_logprobs(self, prompts, steps):
            error = 0.11 if self.drift and self.calls == 4 else 0
            impact = 0 if self.stale else self.value
            return [(p + [2] * steps, [-self.value] + [-impact - error] * (steps - 1)) for p in prompts]

    bank, data = inputs()
    assert pf.cached_switch(Greedy(), bank, data, "ouro")["paired"]["change"] > 0
    with pytest.raises(ValueError):
        pf.cached_switch(Greedy(True), bank, data, "ouro")
    with pytest.raises(ValueError):
        pf.cached_switch(Greedy(drift=True), bank, data, "ouro")


def test_changing_other_equal_length_prompts_must_leave_scores_equal():
    bank, data = inputs()

    class Leaky(Synthetic):
        def logprobs(self, sequences):
            scores = super().logprobs(sequences)
            if len(sequences) == 3 and sequences[1][0] != 2:
                scores[0][-1] -= 1.0e-3
            return scores

    with pytest.raises(ValueError, match="isolation"):
        pf.check(Leaky("ouro"), data, bank)

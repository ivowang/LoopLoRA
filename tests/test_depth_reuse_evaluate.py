"""CPU checks for the four-call Ouro evaluator and its immutable receipts."""
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.loop_correction.deploy import Layout, Worker
from experiments.long_training_retention.catalog import digest, sha


def branch(*updates):
    return dict(subspace=None, updates=list(updates))


def test_fp32_fold_mixed_input_ranks_and_only_one_rounding():
    from experiments.depth_reuse.deploy import fold

    w = torch.ones((3, 5), dtype=torch.bfloat16)
    shared = torch.ones(1, 5), torch.full((3, 1), .003)
    stacked = torch.arange(1., 5.)[:, None, None].expand(4, 2, 5), torch.full((3, 2), .0015)
    updates = [shared, stacked, shared]
    actual = fold(w, branch(*updates))
    assert len(actual) == 4
    for d, out in enumerate(actual):
        dense = sum(b @ (a if a.ndim == 2 else a[d]) for a, b in updates)
        assert torch.equal(out, (w.float() + dense).bfloat16())
        assert out.dtype == w.dtype
    assert not torch.equal(actual[0], actual[-1])
    assert all(torch.equal(v, w) for v in fold(w, branch()))


def test_fold_rejects_malformed_factors_and_training_state():
    from experiments.depth_reuse.deploy import fold

    a, b = torch.ones(4, 2, 5), torch.ones(3, 2)
    for item in (branch((a[:3], b)), branch((a, b.T)), branch((a.bfloat16(), b)),
                 branch((a, b * float('nan'))), dict(branch(), subspace=a)):
        with pytest.raises(ValueError):
            fold(torch.ones(3, 5), item)


def fused():
    attn = nn.Identity()
    module = nn.Linear(5, 9, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    layout = Layout(0, attn, module, (3, 3, 3), "ouro")
    cfg = SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False),
                          model_config=SimpleNamespace(enforce_eager=True))
    engine = SimpleNamespace(vllm_config=cfg, has_unfinished_requests=lambda: False)
    q, v = layout.name
    state = {q: branch((torch.arange(40.).view(4, 2, 5), torch.full((3, 2), .25))),
             v: branch((torch.arange(5.).view(1, 5), torch.ones(3, 1)))}
    return engine, Worker([layout], 4), state


def test_native_fused_call_order_projection_hash_and_restoration():
    from experiments.depth_reuse.deploy import installed

    engine, worker, state = fused()
    lay, = worker.layouts
    q, k, v = lay.base.detach().clone().chunk(3)
    (a, b), = state[lay.name[0]]["updates"]
    (c, e), = state[lay.name[1]]["updates"]
    with installed(engine, worker, state) as key:
        assert len(key) == 64
        for i in range(4):
            lay.enter(None, (), dict(current_ut=i))
            expected = torch.cat([(q.float() + b @ a[i]).bfloat16(), k, (v.float() + e @ c).bfloat16()])
            assert torch.equal(lay.module.weight, expected)
        assert worker.check() == 1
    assert lay.module.weight is lay.base
    assert torch.equal(lay.base, torch.cat([q, k, v]))
    state[lay.name[0]] = branch((a[2], b))
    static = worker.load(state, "inflora")
    with installed(engine, worker, state) as current:
        assert current == static != key


def test_unsafe_or_incomplete_swaps_fail_closed():
    from experiments.depth_reuse.deploy import installed

    engine, worker, state = fused()
    lay, = worker.layouts
    with pytest.raises(ValueError), installed(engine, worker, {}):
        pass
    engine.vllm_config.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError), installed(engine, worker, state):
        pass
    engine.vllm_config.cache_config.enable_prefix_caching = False
    with pytest.raises(ValueError), installed(engine, worker, state):
        lay.enter(None, (), dict(current_ut=0))
    assert lay.module.weight is lay.base


def test_requested_stages_and_budget_endpoints():
    from experiments.depth_reuse.evaluate import wanted

    assert wanted("ouro-trace", "ours", None) == list(range(1, 9))
    assert wanted("ouro-crg", "fisher", None) == list(range(1, 11))
    assert wanted("ouro-trace", "mixed", None) == [8]
    assert wanted("ouro-crg", "ours-extra", [10, 2]) == [10, 2]
    for arm, stages in [("ours", [0]), ("tied", [9]), ("r10", [1, 1]), ("lora", []),
                        ("mixed", [7]), ("../inflora", None)]:
        with pytest.raises(ValueError):
            wanted("ouro-trace", arm, stages)


def write(path, value):
    path.write_text(json.dumps(value))


@pytest.mark.parametrize("clock,step", [("stage", 2292), ("continuous", 4583)])
def test_trace_unequal_boundaries_and_checkpoint_receipts(tmp_path, clock, step):
    from experiments.depth_reuse.evaluate import stage

    expected = dict(tag="ouro-trace", budget=256000, arm="ours", seed=101, depth=4, schedule="plan")
    cfg = dict(expected, clock=clock)
    sig = digest(cfg)
    cuts = {1: dict(g=2291, examples=36328, tokens=72656),
            2: dict(g=4583, examples=72656, tokens=145312)}
    path = tmp_path / "stage-2.pt"
    path.write_bytes(b"checkpoint")
    receipt = dict(cuts[2], signature=sig, stage=2, weights=sha(path), optimizer_step=step)
    tip = dict(signature=sig, g=4583)
    write(tmp_path / "manifest.json", cfg)
    write(tmp_path / "tip.json", tip)
    write(path.with_suffix(".json"), receipt)
    assert stage(tmp_path, expected, cuts, 2) == receipt
    for field in receipt:
        write(path.with_suffix(".json"), dict(receipt, **{field: 0}))
        with pytest.raises(ValueError):
            stage(tmp_path, expected, cuts, 2)
    write(path.with_suffix(".json"), receipt)
    for field in expected:
        with pytest.raises(ValueError):
            stage(tmp_path, dict(expected, **{field: 0}), cuts, 2)
    for bad in [dict(tip, g=4582), dict(tip, signature="old"), dict(tip, g=4584)]:
        write(tmp_path / "tip.json", bad)
        with pytest.raises(ValueError):
            stage(tmp_path, expected, cuts, 2)
    write(tmp_path / "tip.json", tip)
    path.write_bytes(b"replaced")
    with pytest.raises(ValueError):
        stage(tmp_path, expected, cuts, 2)


@pytest.mark.parametrize("tag,counts", [("ouro-trace", [256] * 5 + [41, 162, 200]),
                                         ("ouro-crg", [256] * 10)])
def test_prior_decoder_panel_and_token_caps(tag, counts):
    from experiments.depth_reuse.evaluate import reference
    from experiments.loop_adam.evaluate import decoder_id
    from experiments.loop_correction.evaluate import config
    from looplora.run import EVAL_TOKENS

    spec, panel = reference(tag)
    assert spec["config"] == vars(config(tag))
    assert [p["rows"] for p in panel] == counts
    assert all(p["cap"] == EVAL_TOKENS[p["task"]] and p["decoder"] == decoder_id(spec)
               and len(p["prompts"]) == len(p["ids"]) == 64 for p in panel)
    with pytest.raises(ValueError):
        decoder_id(dict(spec, config=dict(spec["config"], train_depth=3)))


def example(folder, k, task="Py150"):
    from experiments.depth_reuse import evaluate as ev
    from experiments.loop_correction.evaluate import store_file

    crg = task == "binary_alternation"
    header = dict(tag="ouro-crg" if crg else "ouro-trace", budget=256000, arm="ours", seed=101,
                  depth=4, schedule="course", driver="driver", tasks=[task], decoder=dict(torch="test"))
    rows = [dict(id="one", prompt="same", target="abc", metadata=dict(string="01")),
            dict(id="two", prompt="other" if crg else " same ", target="abc", metadata=dict(string="10"))]
    texts = ["0", "invalid"] if crg else ["abc", "abd"]
    tok = SimpleNamespace(bos_token_id=4, eos_token_id=0, encode=lambda s, **kw: [1],
                          decode=lambda ids, **kw: texts[ids[0] - 1])
    panel = dict(task=task, cap=4, position=1, rows=2, hardware="cpu", prompts=digest([[4, 1]] * 2),
                 decoder=digest(header["decoder"]), ids=digest(["one", "two"]))
    items = [dict(id=r["id"], prediction=texts[i], generated_tokens=2, token_ids=[i+1, 0], finish_reason="stop")
             for i, r in enumerate(rows)]
    path = folder / f"stage-{k}.pt"
    path.write_bytes(str(k).encode())
    info = dict(stage=k, weights=sha(path), signature="manifest")
    write(path.with_suffix(".json"), info)
    out = folder / "eval" / f"stage-{k}"
    extra = dict(peak=1, calls=1, elapsed=1., hardware="cpu", prompts=panel["prompts"], caps=4, torch="test",
                 driver="driver", projection_sha256="qv")
    store_file(out, ev.source(header, info, panel), rows, items, extra)
    return out, header, info, panel, rows, tok


@pytest.mark.parametrize("task", ["Py150", "binary_alternation"])
def test_regrade_each_id_preserving_fractional_trace_scores_and_clusters(tmp_path, task):
    from experiments.depth_reuse import evaluate as ev

    args = example(tmp_path, 1, task)
    out, header, info, panel, rows, tok = args
    cell = ev.audit(*args, "qv")
    assert cell["item_ids"] == ["one", "two"]
    assert cell["receipt"] == sha(out / (task + ".json"))
    if task == "Py150":
        assert cell["values"] == [100., 67.] and cell["cluster"] == [0, 0]
        assert cell["score"] == pytest.approx(.835)
    else:
        assert cell["values"] == [100., 0.] and cell["pass"] == cell["valid"] == [1, 0]
    with pytest.raises(ValueError):
        ev.audit(*args, "other")
    with pytest.raises(ValueError):
        ev.audit(out, header, info, dict(panel, prompts="other"), rows, tok, "qv")
    with pytest.raises(ValueError):
        ev.audit(out, header, info, panel, rows[::-1], tok, "qv")
    with pytest.raises(ValueError):
        ev.audit(out, dict(header, driver="changed"), info, panel, rows, tok, "qv")


def test_incremental_publication_is_ordered_idempotent_and_checks_earlier_receipts(tmp_path):
    from experiments.depth_reuse import evaluate as ev
    from experiments.loop_correction.archive import read_gz

    args2 = example(tmp_path, 2)
    _, header, info2, *_ = args2
    cell2 = ev.audit(*args2, "qv")
    path = tmp_path / "records.json.gz"
    ev.publish(tmp_path, header, info2, [cell2])
    assert not read_gz(path)["complete"]
    args1 = example(tmp_path, 1)
    out, _, info1, *_ = args1
    cell1 = ev.audit(*args1, "qv")
    ev.publish(tmp_path, header, info1, [cell1])
    saved = sha(path)
    ev.publish(tmp_path, header, info2, [cell2])
    assert saved == sha(path)
    data = read_gz(path)
    assert data["stages"] == [info1, info2] and data["cells"] == [cell1, cell2]
    with pytest.raises(ValueError):
        ev.publish(tmp_path, header, info2, [cell2, cell2])
    with pytest.raises(ValueError):
        ev.publish(tmp_path, dict(header, driver="other"), info2, [cell2])
    (out / "Py150.jsonl.gz").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        ev.publish(tmp_path, header, info2, [cell2])
    assert saved == sha(path)


def test_greedy_queue_resumes_without_generating_twice(tmp_path, monkeypatch):
    from experiments.depth_reuse import evaluate as ev
    from experiments.loop_correction.archive import read_gz

    engine, worker, state = fused()
    calls = []

    def generate(requests, params, use_tqdm):
        calls.append((params.temperature, params.max_tokens, params.detokenize, len(requests)))
        for i in range(4):
            worker.layouts[0].enter(None, (), dict(current_ut=i))
        return [SimpleNamespace(prompt_token_ids=r["prompt_token_ids"], outputs=[
                    SimpleNamespace(token_ids=[i + 1, 0], finish_reason="stop")])
                for i, r in enumerate(requests)]

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid="cpu"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1)
    out, header, info, panel, rows, tok = example(tmp_path, 1)
    # Simulate a crash after the raw stream was written, but before its receipt.
    (out / "Py150.json").unlink()
    header["decoder"]["torch"] = str(torch.__version__)
    panel["decoder"] = digest(header["decoder"])
    backend = SimpleNamespace(tokenizer=tok, sampling_params=SimpleNamespace,
                              engine=SimpleNamespace(llm_engine=engine, generate=generate))
    for _ in range(2):
        ev.decode(backend, worker, tmp_path, header, info, state, [panel], [rows])
    assert calls == [(0., 4, False, 2)]
    body = read_gz(tmp_path / "records.json.gz")
    assert body.pop("receipt") == digest(body)
    assert body["cells"][0]["values"] == [100., 67.]
    assert worker.layouts[0].module.weight is worker.layouts[0].base

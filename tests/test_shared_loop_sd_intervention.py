from importlib import import_module
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn


def diagnostic():
    return import_module("experiments.shared_loop.sd_intervention")


def bank(*amplitudes):
    def projection():
        return {"all": {"branches": [
            {"a": torch.eye(3)[i:i + 1], "b": torch.ones(1, 1), "c": torch.tensor([float(c)])}
            for i, c in enumerate(amplitudes)], "statistics": {}}}
    return {f"core.0.{name}_proj": projection() for name in ("q", "v")}


def test_independent_interventions_preserve_frozen_directions_and_both_archives():
    sd = diagnostic()
    entry, end = bank(-2, 4), bank(3, -1, -7)
    cells = sd.interventions(entry, end, 3)
    expected = {"restored_off": [-2, 4, 0], "current_off": [3, -1, 0],
                "restored_on": [-2, 4, -7], "current_on": [3, -1, -7]}
    assert cells.keys() == expected.keys()
    for cell, state in cells.items():
        for key, payload in state.items():
            parts = payload["all"]["branches"]
            assert [v["c"].item() for v in parts] == expected[cell]
            for branch, original in zip(parts, end[key]["all"]["branches"], strict=True):
                assert all(torch.equal(branch[name], original[name]) for name in ("a", "b"))
    cells["restored_on"]["core.0.q_proj"]["all"]["branches"][0]["c"].zero_()
    assert sd.amplitudes(cells["restored_off"]) == [-2, 4, 0]
    assert sd.amplitudes(entry) == [-2, 4]
    assert sd.amplitudes(end) == [3, -1, -7]


@pytest.mark.parametrize("bad", ["direction", "amplitude", "stage", "manifest"])
def test_refuse_incompatible_checkpoints(bad):
    entry, end = bank(3), bank(4, 5)
    old = end["core.0.v_proj"]["all"]["branches"][0]
    if bad == "direction":
        old["a"].neg_()
    if bad == "amplitude":
        old["c"].neg_()
    if bad == "manifest":
        del end["core.0.v_proj"]
    with pytest.raises(ValueError):
        diagnostic().interventions(entry, end, 3 if bad == "stage" else 2)


class PackedModel(nn.Module):
    shift = 0

    def forward(self, input_ids, positions):
        return torch.stack((input_ids + self.shift, positions, -positions, -input_ids), dim=1).float()

    def compute_logits(self, x):
        return 3 * torch.tanh(x / 3)


class Engine:
    config = SimpleNamespace(vllm_max_num_batched_tokens=6, vllm_max_num_seqs=3, eval_batch=3)

    def __init__(self):
        self.model = PackedModel()
        self.calls = []
        self.corrupt = False

    def generate_tokens(self, inputs, maximum):
        assert maximum == 1
        self.calls.append(inputs)
        # The scheduler can rearrange requests within its flattened eager prefill.
        ids = torch.tensor([t for seq in reversed(inputs) for t in seq])
        pos = torch.tensor([i for seq in reversed(inputs) for i in range(len(seq))])
        if self.corrupt:
            ids[0] += 1
        self.model(input_ids=ids, positions=pos)
        return [[0]] * len(inputs)


def test_teacher_batches_shift_answer_positions_and_undo_physical_reordering():
    sd = diagnostic()
    engine = Engine()
    pairs = [([1, 2], [1, 3]), ([2], [2]), ([3, 4, 5], [0, 1, 3])]
    hidden = sd.teacher_hidden(engine, engine.model, pairs)
    assert len(engine.calls) == 2
    assert sorted(sum(engine.calls, [])) == sorted([p + a[:-1] for p, a in pairs])
    torch.testing.assert_close(hidden[:, :2], torch.tensor([[2, 1], [1, 2], [2, 0], [5, 2], [0, 3], [1, 4.]]))
    assert not engine.model._forward_hooks
    engine.corrupt = True
    with pytest.raises(ValueError):
        sd.teacher_hidden(engine, engine.model, pairs)
    assert not engine.model._forward_hooks


def test_kl_uses_full_native_head_and_entry_to_cell_direction():
    sd = diagnostic()
    model = PackedModel()
    pairs = [([9], [0, 2]), ([8, 7], [1])]
    entry = torch.tensor([[1., 2., 4.], [2., 3., -1.], [1., -1., 1.]])
    end = -2 * entry
    logp, logq = (model.compute_logits(x).double().log_softmax(-1) for x in (entry, end))
    nll = -logq[torch.arange(3), [0, 2, 1]]
    kl = (logp.exp() * (logp - logq)).sum(-1)
    scored = sd.target_metrics(model, pairs, end, entry, chunk=1)
    assert scored[0] == pytest.approx(dict(nll=float(nll[:2].mean()), kl=float(kl[:2].mean()),
                                            nll_first=float(nll[0]), kl_first=float(kl[0])))
    assert scored[1]["kl"] == pytest.approx(float(kl[-1]))
    assert sd.target_metrics(model, pairs, entry)[0]["kl"] == 0
    with pytest.raises(ValueError):
        sd.target_metrics(model, pairs, end, entry[:-1])


def test_grading_keeps_strict_trace_and_crg_format_failures_separate():
    sd = diagnostic()
    trace = sd.grade("FOMC", {"target": "A"}, " A\n", "stop")
    assert trace["score"] == 0 and trace["trimmed_score"] == 100
    assert sd.grade("ScienceQA", {"target": "A"}, "A prose", "stop")["score"] == 100
    row = dict(metadata={"matrix": [[0, 1], [1, 1]]}, target="0 1\n1 2")
    good = sd.grade("binary_matrix", row, "[[0,1],[1,2]]", "stop")
    assert good["score"] == good["format_valid"] == good["cell_score"] == 100
    wrong = sd.grade("binary_matrix", row, "0 1\n1 1", "stop")
    assert wrong["score"] == 0 and wrong["valid_wrong"] == 100 and wrong["cell_score"] == 75
    bad = sd.grade("binary_matrix", row, "0 1\n", "length")
    assert bad["at_limit"] == 100 and bad["format_valid"] == bad["valid_wrong"] == bad["cell_score"] == 0
    with pytest.raises(ValueError):
        sd.grade("FOMC", {"target": "A"}, "A", "abort")


def test_paired_differences_and_task_weighting_on_opposite_transitions():
    sd = diagnostic()
    def item(score):
        return {key: {"score": n, "nll": 1 - n / 100} for key, n in zip(sd.CELLS, score, strict=True)}
    a = item([100, 0, 75, 50])
    diff = sd.paired(a)
    assert diff["end_minus_entry"]["score"] == -50
    assert diff["restore_on"]["score"] == 25
    assert diff["restore_off"]["score"] == 100
    assert diff["restore_x_enable"]["score"] == -75
    assert diff["restore_x_enable"]["nll"] == .75
    b = item([0, 0, 0, 100])
    summary = sd.aggregate({"a": [a, a], "b": [b]})
    assert summary["cells"]["current_on"]["score"] == 75
    assert summary["paired"]["end_minus_entry"]["score"] == 25
    assert summary["paired"]["end_minus_entry"]["score_loss"] == 25
    assert summary["paired"]["end_minus_entry"]["score_gain"] == 50
    assert summary["count"] == 3
    with pytest.raises(ValueError):
        sd.aggregate({"a": [a], "b": []})


def test_paired_bootstrap_resamples_prompts_together_and_retains_task_weights():
    sd = diagnostic()
    first = {name: dict(score=n) for name, n in zip(sd.CELLS, [0, 25, 50, 75], strict=True)}
    other = {name: dict(score=100 - v["score"]) for name, v in first.items()}
    tasks = {"a": [first, other], "b": [first]}
    ci = sd.aggregate(tasks)["paired_score_ci95"]
    assert ci == sd.aggregate(tasks)["paired_score_ci95"]
    assert ci["restore_x_enable"] == [0, 0]
    assert ci["end_minus_entry"] == [0, 75]


class Replay(Engine):
    config = SimpleNamespace(model="ouro", train_depth=4, max_length=16, max_new_tokens=0,
                             vllm_max_num_batched_tokens=32, vllm_max_num_seqs=4, eval_batch=4)
    tokenizer = SimpleNamespace(
        bos_token_id=None,
        encode=lambda s, add_special_tokens: [int(t) for t in s],
        decode=lambda tokens, **kwargs: "".join(map(str, tokens)),
    )

    def __init__(self):
        super().__init__()
        self.restores = []
        self.prompts = []

    def restore(self, state):
        self.restores.append(diagnostic().amplitudes(state))
        self.model.shift = int(sum(self.restores[-1]))

    def _completions(self, inputs, maximum):
        self.prompts.append((inputs, maximum))
        return [SimpleNamespace(token_ids=[self.model.shift], finish_reason="stop") for _ in inputs]


def test_switch_replays_each_endpoint_pairs_every_prompt_and_separates_old_new(monkeypatch):
    sd = diagnostic()
    engine = Replay()
    runner = SimpleNamespace(get_model=lambda: engine.model)
    monkeypatch.setattr(sd, "worker_weights", lambda r, model: {"q": r.get_model().shift})
    rows = {"C-STANCE": [dict(id="old", prompt="12312", target="1")],
            "FOMC": [dict(id="new", prompt="213", target="3" * 13)]}
    panels = sd.prepare(engine, rows)
    result = sd.switch(engine, runner, panels, bank(1), bank(2, 1))
    assert engine.restores == [[1], [1, 0], [2, 0], [1, 1], [2, 1]]
    assert engine.prompts == [([[1, 2, 1, 2]], 12), ([[2, 1, 3]], 12)] * 5
    summary = result["summary"]
    assert summary["task"] == "FOMC" and summary["entry_checked"] == 2
    assert summary["old"]["cells"]["restored_off"]["score"] == 100
    assert summary["old"]["paired"]["end_minus_entry"]["score"] == -100
    assert summary["new"]["cells"]["current_on"]["kl"] > 0
    assert summary["old"]["cells"]["restored_off"]["kl"] == 0
    old, new = result["rows"]["C-STANCE"][0], result["rows"]["FOMC"][0]
    assert old["id"] == "old" and old["prompt_truncated"]
    assert old["generation"]["current_on"]["prediction"] == "3"
    assert old["paired"]["end_minus_entry"]["score"] == -100
    assert new["target_tokens"] == 12 and new["target_truncated"]
    assert len(engine.calls) == 8


def test_entry_mismatch_cannot_pass_as_a_rollback(monkeypatch):
    sd = diagnostic()
    engine = Replay()
    runner = SimpleNamespace(get_model=lambda: engine.model)
    monkeypatch.setattr(sd, "worker_weights", lambda r, model: {"q": len(engine.restores)})
    rows = {task: [dict(id=i, prompt=str(i), target="1")] for i, task in enumerate(["C-STANCE", "FOMC"])}
    with pytest.raises(ValueError, match="entry"):
        sd.switch(engine, runner, sd.prepare(engine, rows), bank(1), bank(2, 1))


@pytest.fixture
def memory(monkeypatch):
    sd = diagnostic()
    files = {}

    class Path(str):
        def __truediv__(self, name):
            return Path(f"{self}/{name}")

        def is_file(self):
            return self in files

        def mkdir(self, **kwargs):
            pass

        def open(self, mode):
            return nullcontext()

    monkeypatch.setattr(sd, "read", files.__getitem__)
    monkeypatch.setattr(sd.run, "write_json", files.__setitem__)
    monkeypatch.setattr(sd.run, "dataset_hash", lambda path: sd.digest(files[path]))
    monkeypatch.setattr(sd, "worker_weights", lambda r, model: {"q": r.get_model().shift})
    return Path("memory"), files


def test_journal_resumes_after_interrupt_and_rejects_modified_predictions_or_inputs(memory):
    sd = diagnostic()
    folder, files = memory
    rows = {t: [dict(id=i, prompt=str(i), target="1")] for i, t in enumerate(["C-STANCE", "FOMC", "ScienceQA"])}
    engine = Replay()
    runner = SimpleNamespace(get_model=lambda: engine.model)
    panels = sd.prepare(engine, rows)
    done = []

    def compute(stage):
        done.append(stage)
        selected = {t: panels[t] for t in list(rows)[:stage]}
        return sd.switch(engine, runner, selected, bank(*([1] * (stage - 1))), bank(*([1] * stage)))

    def interrupted(stage):
        if stage == 3:
            raise RuntimeError("interrupt")
        return compute(stage)

    binding = dict(inputs="sig", model="ouro", benchmark="trace")
    with pytest.raises(RuntimeError, match="interrupt"):
        sd.journal(folder, rows, binding, interrupted)
    assert done == [2] and folder / "complete.json" not in files
    with pytest.raises(ValueError):
        sd.journal(folder, rows, binding | {"inputs": "other"}, compute)
    complete = sd.journal(folder, rows, binding, compute)
    assert done == [2, 3]
    assert complete == files[folder / "complete.json"] == sd.journal(folder, rows, binding)
    assert set(complete["stages"]) == {"2", "3"}
    files[folder / "stage-2.json"]["rows"]["FOMC"][0]["generation"]["current_on"]["prediction"] = "changed"
    with pytest.raises(ValueError):
        sd.journal(folder, rows, binding)


@pytest.mark.parametrize("changed", [False, True])
def test_case_reuses_one_eager_engine_and_only_loads_tune(monkeypatch, memory, changed):
    sd = diagnostic()
    folder, files = memory
    engine = Replay()
    tasks = ["C-STANCE", "FOMC", "ScienceQA"]
    loaded, built = [], []

    def rows(cfg, bench, task, part):
        loaded.append((cfg.eval_split, part))
        return [dict(id=task, prompt=str(tasks.index(task)), target="1")]

    def build(cfg, n):
        built.append((cfg.method, n))
        return engine

    runner = SimpleNamespace(get_model=lambda: engine.model)
    archive = SimpleNamespace(bank=lambda m, b, method, i: bank(*([1] * i)))
    monkeypatch.setattr(sd.protocol, "ROOT", folder)
    monkeypatch.setattr(sd.protocol, "order", lambda cfg, bench: tasks)
    monkeypatch.setattr(sd.protocol, "check_data", lambda cfg, bench, splits: None)
    monkeypatch.setattr(sd.panel, "rows", rows)
    expected = sd.digest({t: [sd.digest([i])] for i, t in enumerate(tasks)})
    monkeypatch.setattr(sd, "_identity", lambda cfg, bench, rows: {
        "inputs": sd.digest(rows), "prefixes_sha256": "different" if changed else expected})
    monkeypatch.setattr(sd, "_runtime", lambda engine, cfg: (runner, {"runtime": "pinned"}))
    monkeypatch.setattr(sd, "engine_for", build)
    monkeypatch.setattr(sd, "import_module", lambda name: archive)
    monkeypatch.setattr(sd.fcntl, "flock", lambda *args: None)
    if changed:
        with pytest.raises(ValueError, match="prefix"):
            sd.run_case("ouro", "trace")
        assert not files and not engine.restores
        return
    original = sd.run_case("ouro", "trace")
    assert original["generations"] == 20 and original["entry_checked"] == 5
    assert sd.verify_case("ouro", "trace") == original == sd.run_case("ouro", "trace")
    assert set(loaded) == {("dev", "tune")}
    assert built == [("sd_lora", 3)]
    assert folder / "sd-diagnostic" / "ouro" / "trace" / "complete.json" in files


def test_runtime_refuses_parallel_graph_or_prefix_cached_inference(monkeypatch):
    sd = diagnostic()
    cfg = SimpleNamespace(model="ouro", train_depth=4)
    options = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True),
                              parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                              cache_config=SimpleNamespace(enable_prefix_caching=False))
    executor = SimpleNamespace(driver_worker=SimpleNamespace(worker=SimpleNamespace(model_runner="runner")))
    core = SimpleNamespace(vllm_config=options, model_executor=executor)
    engine = SimpleNamespace(engine=SimpleNamespace(llm_engine=core), depth=4, config=cfg, weights="stub")
    monkeypatch.setattr(sd, "version", lambda package: "0.18.0")
    monkeypatch.setattr(sd, "_base_hash", lambda model: "weights")
    monkeypatch.setattr(sd.run, "dataset_hash", lambda path: "weights")
    assert sd._runtime(engine, cfg)[0] == "runner"
    for section, key, wrong in (("model_config", "enforce_eager", False),
                                ("parallel_config", "tensor_parallel_size", 2),
                                ("cache_config", "enable_prefix_caching", True)):
        with monkeypatch.context() as patch:
            patch.setattr(getattr(options, section), key, wrong)
            with pytest.raises(ValueError):
                sd._runtime(engine, cfg)


@pytest.mark.parametrize("model,bench", [("ouro", "trace"), ("inkling", "crg")])
def test_uses_only_tune_prefixes_from_the_token_collision_audit(model, bench, monkeypatch):
    sd = diagnostic()
    cfg = sd.protocol.recipe(model, bench, "native-sd-lora")
    task = sd.protocol.order(cfg, bench)[0]
    rows = {task: [dict(id="sample", prompt="q", target="t")]}
    source = dict(manifest="manifest", samples={task: {"sample": ["historical", "anonymous"],
                                                      "audit": ["other", "other"]}})
    original = sd.read
    monkeypatch.setattr(sd, "read", lambda name: source if name.parent == sd.panel.PANEL else original(name))
    monkeypatch.setattr(sd.protocol, "spec", lambda *args: {"manifest_sha256": "manifest"})
    observed = sd._identity(cfg, bench, rows)
    assert observed["prefixes_sha256"] == sd.digest({task: ["historical"]})
    assert len(observed["base_sha256"]) == 64

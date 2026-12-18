"""Small exact checks of the scope of a probe and of the marginal score."""
from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from looplora.adapters import Basis
from looplora.lora import SharedFisherLoRAAdapter
from looplora.training import Encoded, pack_examples

MODULE = "experiments.fisher-paths-seed11"
paths = import_module(MODULE + ".estimators")


class ScalarBank:
    def __init__(self, weight=.67):
        self.weight = weight
        self.part = SharedFisherLoRAAdapter(1, 1, Basis("static", 4), device="cpu")
        self.part.start_task(1)
        self.part.finish_task()
        self.backend = self
        self.model = nn.Linear(1, 1).requires_grad_(False)
        self.tokenizer = SimpleNamespace(pad_token_id=0)

    def parts(self):
        return (self.part,)

    def set_folded(self, enabled):
        self.part.set_folded(enabled)

    def calibration_context(self):
        return nullcontext()

    def hidden(self, ids, attention, depth):
        x = ids.float().unsqueeze(-1)
        for t in range(1, depth + 1):
            x = self.weight * x + self.part(x, t)
        return x

    def project(self, h):
        return torch.cat((h, -h), dim=-1)


EX = [Encoded([1, 2, 1], [2, 1]), Encoded([3, 1], [1])]


def reference(w, depths, local):
    h = torch.tensor([1., 2., 3.])
    states = torch.stack([h * (w.detach() if local else w) ** (d-1) * w for d in depths])
    return torch.stack((states, -states), -1).softmax(-1).mean(0)


@pytest.mark.parametrize("name,readouts", [
    ("final-local", (4,) * 6), ("multi-local", (2, 2, 3, 3, 4, 4)),
    ("prediction-only", (2, 2, 3, 3, 4, 4)), ("prediction-only", (2, 2, 2, 3, 3, 3)),
])
def test_exact_probe_summary(name, readouts):
    bank = ScalarBank()
    samples = []
    original = torch.multinomial

    def record(probs, *args, **kwargs):
        y = original(probs, *args, **kwargs)
        samples.append((probs.detach().clone(), y))
        return y

    with patch.object(torch, "multinomial", record):
        result = paths.calibrate(bank, EX, arm=name, device="cpu", depth=max(readouts), seed=11,
                                 micro_batch=2, width=3, sketch_rank=1, readout_depths=readouts)
    assert len(samples) == 6 and result["draws"] == 6 and result["tokens"] == 3
    assert result["estimator"] == name
    assert bank.part.probe is None and bank.part.probe_outputs is None
    grads = []
    local = name != "prediction-only"
    for d, (probs, y) in zip(readouts, samples, strict=True):
        w = torch.tensor(bank.weight, requires_grad=True)
        expected = reference(w, (d,) if local else sorted(set(readouts)), local)
        torch.testing.assert_close(probs, expected.detach())
        grad, = torch.autograd.grad(expected.log().gather(1, y).sum(), w)
        grads.append(grad.square())
    expected = torch.stack(grads).mean() / result["tokens"]
    c, = bank.part.history
    torch.testing.assert_close((c @ c.T).squeeze(), expected)
    assert abs(result["trace_sum"] - expected) < 1e-5
    assert abs(result["captured_trace_sum"] - expected) < 1e-5
    if not local:
        assert result["posterior_error"] < 1e-5
        assert result["readout_passes"] == {d: 6 for d in set(readouts)}


def test_joint_gradient_and_task_gradient_survive_local_calibration():
    from looplora.shared_fisher import calibrate_shared
    settings = dict(device="cpu", depth=4, seed=1, micro_batch=1, width=2,
                    sketch_rank=1, readout_depths=(4,) * 6)
    local, joint = ScalarBank(1.), ScalarBank(1.)
    paths.calibrate(local, EX[:1], arm="final-local", **settings)
    calibrate_shared(joint, EX[:1], **settings)
    assert joint.part.history[0].abs().item() > 0
    torch.testing.assert_close(local.part.history[0].abs() * 4, joint.part.history[0].abs())
    batch = pack_examples(EX, 0, "cpu")
    local.part.start_task(1)
    b = local.part.branches[-1]
    b.a.data.fill_(1.)
    grad, = torch.autograd.grad(local.hidden(batch.ids, batch.attention, 4).sum(), b.b)
    assert grad.item() == 4 * batch.ids.sum().item()


def test_cleanup_and_rejected_variants():
    bank = ScalarBank()
    settings = dict(device="cpu", depth=4, seed=42, micro_batch=2, width=2, sketch_rank=1)
    for arm, ds in (("final-local", (2, 3, 4)), ("multi-local", (4,)*6),
                    ("prediction-only", (2, 2, 3, 4)), ("other", (4,)*6)):
        with pytest.raises(ValueError):
            paths.calibrate(bank, EX, arm=arm, readout_depths=ds, **settings)
    for arm in ("multi-local", "prediction-only"):
        with patch.object(bank, "project", side_effect=RuntimeError("broken")), pytest.raises(RuntimeError):
            paths.calibrate(bank, EX, arm=arm, readout_depths=(2,2,3,3,4,4), **settings)
        assert bank.part.probe is None and not bank.part.history


def test_all_four_panels_only_change_readouts_and_run_location(tmp_path):
    from looplora.run import configuration_recipe
    run = import_module(MODULE + ".runner")
    import json
    for model, bench, arm in run.PRIORITY:
        cfg = run.recipe(tmp_path, model, bench, arm)
        cfg.validate()
        _, original = run.protocol.archive(model, bench, run.MAIN)
        assert json.loads(json.dumps(configuration_recipe(cfg))) == json.loads(json.dumps(configuration_recipe(run.protocol.config(original)))) | {
            "run_dir": str(tmp_path / model / bench / arm),
            "frozen_reference": (str(tmp_path / model / bench / "frozen-reference.json")
                                 if (model, bench) == ("ouro", "crg") else original["config"]["frozen_reference"]),
            "shared_fisher_readouts": list(paths.readouts(arm, cfg.train_depth))}
        assert cfg.auxiliary_depth_weight == 0 and cfg.strength == .1 and cfg.rank == 8
        assert cfg.train_depth == {"ouro": 4, "inkling": 3}[model]
        assert cfg.seed == 11 and cfg.full_task_grid and cfg.eval_backend == "vllm"
    assert len(run.PRIORITY) == len(set(run.PRIORITY)) == 12
    assert all(job.cards == 1 for job in run.jobs(tmp_path, False))


def test_calibration_accounting_rejects_wrong_path_and_draws():
    run = import_module(MODULE + ".runner")
    for model, bench, arm in run.PRIORITY:
        cfg = run.recipe(run.ROOT, model, bench, arm)
        ds = tuple(cfg.shared_fisher_readouts)
        counts = {d: 6 if arm == "prediction-only" else ds.count(d) for d in set(ds)}
        row = dict(draws=6, tokens=7, score_tokens=42, readout_passes=counts, rank=24,
                   tokens_by_depth={d: n*7 for d, n in counts.items()}, estimator=arm,
                   trace_sum=3., captured_trace_sum=1., seconds=5., posterior_error=1.e-6)
        run.check_calibration(row, cfg, arm, 7)
        for change in (dict(estimator="other"), dict(draws=2), dict(readout_passes={}),
                       dict(score_tokens=43), dict(captured_trace_sum=5.)):
            with pytest.raises(ValueError):
                run.check_calibration(row | change, cfg, arm, 7)


def test_preflight_job_dependencies_and_runtime():
    run = import_module(MODULE + ".runner")
    jobs = run.jobs(run.DEV, True)
    assert len(jobs) == 25
    assert sum(job.name.endswith("develop") for job in jobs) == len(run.PRIORITY)
    for model, bench, arm in run.PRIORITY:
        cfg = run.recipe(run.DEV, model, bench, arm, dev=True)
        cfg.validate()
        assert cfg.rank == 8 and cfg.eval_split == "dev" and cfg.stage_limit == 2
        train = run.task(run.DEV, model, bench, arm, True, "train")
        eval_job = run.task(run.DEV, model, bench, arm, True, "develop")
        assert eval_job.inputs == train.outputs
        assert train.cards == eval_job.cards == 1


def test_renewed_frozen_guard():
    run = import_module(MODULE + ".runner")
    row = {"sample": {"count": 1, "score": .23, "ids_sha256": "abc", "predictions_sha256": "123", "seconds": 4.}}
    assert not run.frozen_changes(row, {"sample": row["sample"] | {"seconds": 30.}})
    assert run.frozen_changes(row, {"sample": row["sample"] | {"predictions_sha256": "546"}}) == ["sample"]
    for key, value in (("count", 2), ("score", .45), ("ids_sha256", "xyz")):
        with pytest.raises(ValueError):
            run.frozen_changes(row, {"sample": row["sample"] | {key: value}})


def test_nonzero_lora_and_projection_signs_match_dense_derivatives():
    class VectorBank(ScalarBank):
        def __init__(self):
            super().__init__()
            self.part = SharedFisherLoRAAdapter(2, 2, Basis("static", 4), device="cpu")
            self.part.start_task(1)
            self.part.finish_task()
            self.part.branches[0].a.copy_(torch.tensor([[.3, .2]]))
            self.part.branches[0].b.copy_(torch.tensor([[.4], [-.2]]))

        def hidden(self, ids, attention, depth):
            x = torch.stack([ids.float(), ids.float().sin()], -1)
            for step in range(1, depth + 1):
                x = (x * .65 + self.part(x, step)).tanh()
            return x

        def project(self, h):
            return h

    batch = pack_examples(EX, 0, "cpu")
    seed = 43
    for arm in ("multi-local", "prediction-only"):
        bank = VectorBank()
        draws = []
        actual = []
        add, multinomial = paths.RowSketch.add, torch.multinomial

        def record(sketch, rows):
            actual.append(rows.clone())
            return add(sketch, rows)

        def sample(probs, *args, **kwargs):
            y = multinomial(probs, *args, **kwargs)
            draws.append(y)
            return y

        ds = paths.readouts(arm, 4)
        with patch.object(paths.RowSketch, "add", record), patch.object(torch, "multinomial", sample):
            paths.calibrate(bank, EX, arm=arm, device="cpu", depth=4, seed=seed, micro_batch=2,
                            width=8, sketch_rank=2, readout_depths=ds)
        ref = []
        for i, (y, d) in enumerate(zip(draws, ds, strict=True)):
            w = bank.part.dense_update().requires_grad_()
            terms = []
            local = arm == "multi-local"
            for k in ((d,) if local else (2, 3, 4)):
                x = torch.stack([batch.ids.float(), batch.ids.float().sin()], -1)
                for step in range(1, k + 1):
                    layer = w.detach() if local and step < k else w
                    x = (.65*x + x @ layer.T).tanh()
                terms.append(x[:, :-1][batch.labels[:, 1:] != -100].softmax(-1))
            grad, = torch.autograd.grad(torch.stack(terms).mean(0).gather(1, y).log().sum(), w)
            h = torch.randint(2, (2, 8), generator=torch.Generator().manual_seed(seed+i)).float()*2 - 1
            ref.append(h.T @ grad)
        torch.testing.assert_close(actual[0][0], torch.cat(ref), rtol=1e-5, atol=1e-6)


def test_stress_selects_native_microbatches():
    run = import_module(MODULE + ".runner")
    data = [Encoded([1] * n, [1] * k) for n, k in [(10,2),(6,2),(7,4),(6,5),(10,3)]]
    assert run.stress_batch(data, 2, "ScienceQA") == data[2:4]
    assert run.stress_batch(data, 2, "MeetingBank") == data[0:2]

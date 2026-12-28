from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looplora.backends import Backend
from looplora.inflora_layer import InfLoRALinear
from looplora.training import Encoded


# A real token may have the same ID as padding. The final batch also has
# a different number of answers per row than the first four examples.
ROWS = [Encoded([1, 0, 3], [0, 3]), Encoded([2, 3, 4, 1], [1]),
        Encoded([0, 4], [4]), Encoded([2, 1, 3], [3]), Encoded([4, 3, 2, 1], [3, 2, 1])]


class Repeated(Backend):
    def __init__(self):
        model = nn.Module()
        model.embed = nn.Embedding(5, 3)
        model.q_proj = InfLoRALinear(nn.Linear(3, 3, bias=False))
        model.v_proj = InfLoRALinear(nn.Linear(3, 2, bias=False))
        model.lm_head = nn.Linear(3, 5)
        super().__init__(model, SimpleNamespace(pad_token_id=0))
        for layer in (model.q_proj, model.v_proj):
            layer.restore(dict(updates=[(torch.ones(1, 3), torch.full((layer.base.out_features, 1), .1))],
                               subspace=None))
        model.train()
        model.v_proj.eval()
        self.calls[:] = [1, 2]
        self.step = 2
        self.steps = (1, 2, 3, 4)
        self.sizes = []

    def hidden(self, input_ids, attention_mask, depth):
        self.begin(depth)
        assert depth == 4 and not any(m.training for m in self.model.modules())
        assert not any(p.requires_grad for p in self.model.parameters())
        self.sizes.append(len(input_ids))
        x = self.model.embed(input_ids)
        for self.step in self.steps:
            self.calls.append(self.step)
            q = self.model.q_proj(x)
            v = self.model.v_proj(.5 * x + .25)
            x = torch.tanh(x + q + F.pad(v, (0, 1)))
        return x


@pytest.fixture
def learner():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(84)
        backend = Repeated()
    layers = {name: getattr(backend.model, name) for name in ("q_proj", "v_proj")}
    return SimpleNamespace(backend=backend, layers=layers, depth=4)


def reference(e):
    """Separate trainable weight copies per use, unpadded forward per example."""
    weights = {k: v.merged_weight.repeat(4, 1, 1).requires_grad_() for k, v in e.layers.items()}
    grams = {k: torch.zeros(4, 3, 3) for k in weights}
    losses = []
    for row in ROWS:
        x = e.backend.model.embed(torch.tensor(row.ids))
        for i in range(4):
            y = .5 * x + .25
            grams["q_proj"][i] += x.detach().T @ x.detach()
            grams["v_proj"][i] += y.detach().T @ y.detach()
            q = F.linear(x, weights["q_proj"][i])
            v = F.linear(y, weights["v_proj"][i])
            x = torch.tanh(x + q + F.pad(v, (0, 1)))
        logits = e.backend.project(x[-len(row.target_ids)-1:-1])
        losses.append(F.cross_entropy(logits, torch.tensor(row.target_ids), reduction="none"))
    torch.cat(losses).mean().backward()
    return ({k: gram / sum(len(row.ids) for row in ROWS) for k, gram in grams.items()},
            {k: weight.grad for k, weight in weights.items()})


def state(backend):
    modes = [(m.training, list(m._forward_hooks), list(m._forward_pre_hooks)) for m in backend.model.modules()]
    params = [(id(t), t._version, t.requires_grad) for t in (*backend.model.parameters(), *backend.model.buffers())]
    assert all(p.grad is None for p in backend.model.parameters())
    return backend.step, list(backend.calls), modes, params, torch.get_rng_state().numpy().tobytes()


@pytest.mark.parametrize("operation", ["moments", "gradients"])
def test_untied_reference_and_state(learner, operation):
    from experiments.depth_reuse import calibration

    grams, gradients = reference(learner)
    expected = grams if operation == "moments" else gradients
    before = state(learner.backend)
    with torch.no_grad():
        actual = getattr(calibration, operation)(learner, ROWS)
    assert state(learner.backend) == before
    assert learner.backend.sizes == [4, 1]
    assert actual.keys() == expected.keys()
    for k, value in actual.items():
        assert not value.requires_grad and value.dtype == torch.float32 and value.device.type == "cpu"
        torch.testing.assert_close(value, expected[k], atol=2e-7, rtol=1e-5)


@pytest.mark.parametrize("steps", [(1, 2, 3), (1, 2, 2, 4), (0, 1, 2, 3)])
@pytest.mark.parametrize("operation", ["moments", "gradients"])
def test_reject_bad_reuses_and_remove_hooks_on_failure(learner, steps, operation):
    from experiments.depth_reuse import calibration

    learner.backend.steps = steps
    before = state(learner.backend)
    with pytest.raises(RuntimeError, match="reuse"):
        getattr(calibration, operation)(learner, ROWS)
    assert state(learner.backend) == before


def test_requires_frozen_model_and_labeled_rows(learner):
    from experiments.depth_reuse.calibration import gradients, moments

    with pytest.raises(ValueError, match="target"):
        gradients(learner, [Encoded([1, 3], [])])
    with pytest.raises(ValueError):
        moments(learner, [])
    learner.backend.model.q_proj.start_task(torch.ones(1, 3))
    for operation in (gradients, moments):
        with pytest.raises(ValueError, match="frozen"):
            operation(learner, ROWS)
    assert learner.backend.sizes == []

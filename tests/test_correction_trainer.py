from types import SimpleNamespace
import unittest

import torch
from torch import nn

from looplora.backends import Backend, Target
from looplora.training import Encoded, AdapterBank, METHODS, pack_examples, readout_losses
from experiments.loop_correction.learn import Trainer, restore_vector


class Toy(Backend):
    def __init__(self):
        super().__init__(nn.ModuleDict({"q": nn.Linear(4, 4), "v": nn.Linear(4, 4),
                                        "embedding": nn.Embedding(7, 4), "lm_head": nn.Linear(4, 7)}),
                         SimpleNamespace(pad_token_id=0, eos_token_id=6))

    def targets(self):
        for name in ("q", "v"):
            yield Target(name, self.model, name)

    def hidden(self, input_ids, attention_mask, depth):
        x = self.model.embedding(input_ids)
        for self.step in range(1, depth+1):
            x = self.model.q(x) + self.model.v(x).tanh()
        return x


def toy():
    torch.manual_seed(14)
    backend = Toy()
    bank = AdapterBank(backend, METHODS['lora'], 3, 2.)
    bank.start_task(2)
    for part in bank.parts():
        nn.init.normal_(part.branches[0].b, std=.1)
    params = [p for p in backend.model.parameters() if p.requires_grad]
    items = [Encoded([i, j, k], [j, k]) for i in range(3) for j, k in enumerate(range(7))]
    backend.model.train()
    return SimpleNamespace(backend=backend, bank=bank, params=params, layers=bank.layers,
                           opt=torch.optim.AdamW(params, lr=.0003, weight_decay=0.),
                           depth=3, cfg=dict(micro_rows=3, microbatch_tokens=16, calibration_batch=2)), items


class Train(unittest.TestCase):
    def test_retention_respects_token_count_and_restores_flags(self):
        from experiments.loop_correction.learn import retain_layers
        layers = [SimpleNamespace(gradient_checkpointing=True) for _ in range(5)]
        with self.assertRaises(ArithmeticError), retain_layers(layers, 8192, 20000):
            self.assertEqual([m.gradient_checkpointing for m in layers], [False]*2 + [True]*3)
            raise ArithmeticError("backward failure")
        self.assertTrue(all(m.gradient_checkpointing for m in layers))
        with retain_layers(layers, 16, 8192):
            self.assertTrue(all(not m.gradient_checkpointing for m in layers))
        self.assertTrue(all(m.gradient_checkpointing for m in layers))
        layers[2].gradient_checkpointing = False
        with self.assertRaises(ValueError), retain_layers(layers, 32, 8192):
            pass
        self.assertFalse(layers[2].gradient_checkpointing)

    def test_matches_plain_step(self):
        e, items = toy()
        ref, _ = toy()
        trainer = Trainer(e)
        info = trainer.step(items[:6])
        for group in [items[:3], items[3:6]]:
            loss, _ = readout_losses(ref.backend, pack_examples(group, 0, 'cpu'), 3, 0.)
            (loss/12).backward()
        torch.nn.utils.clip_grad_norm_(ref.params, 1.)
        ref.opt.step()
        for x, y in zip(e.params, ref.params):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(info["micro"], 2)
        self.assertEqual(trainer.coefficients().count_nonzero(), 0)
        self.assertEqual(len(e.opt.state), len(e.params))

    def test_calibration_and_resume(self):
        e, items = toy()
        trained = Trainer(e)
        before = trained.theta()
        result = trained.calibrate(items, groups=2)
        self.assertGreater(sum(q['selected'] for q in result), 0)
        self.assertTrue(torch.equal(trained.theta(), before))
        self.assertTrue(e.backend.model.training)
        self.assertIsNotNone(trained.history.rho)
        self.assertTrue(all(p.grad is None for p in e.backend.model.parameters()))
        st = trained.state()
        f, _ = toy()
        other = Trainer(f, state=st)
        for i in (0, 3, 6):
            a = trained.step(items[i:i+6])
            b = other.step(items[i:i+6])
            self.assertEqual(a, b)
            self.assertTrue(torch.equal(other.coefficients(), trained.coefficients()))
            self.assertTrue(torch.equal(other.theta(), trained.theta()))
        self.assertLess(trained.audit(), 1e-8)
        with self.assertRaises(ValueError):
            restore_vector(torch.ones(10), e.params)

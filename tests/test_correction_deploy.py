import unittest

import torch
from torch import nn
from types import SimpleNamespace

from experiments.loop_correction.deploy import (Projection, install_native, Layout, Worker,
                                                  expected_stages, fold, decode_keys)
from looplora.backends import Target


def checkpoint():
    torch.manual_seed(43)
    keys = ["core.0.q_proj", "core.0.v_proj"]
    coefs = torch.randn(2, 4, 2)
    factors = {key: {"all": {"branches": [dict(a=torch.randn(2, 5), b=torch.randn(3, 2))]}}
               for key in keys}
    return dict(factors=factors, keys=keys, c=coefs-coefs.mean(1, keepdim=True))


class Deploy(unittest.TestCase):
    def test_rows_and_positions(self):
        self.assertEqual(expected_stages("mixed", 3), [3])
        self.assertEqual(expected_stages("ours", 3), [1, 2, 3])
        self.assertEqual(list(decode_keys(3, "readouts")), [(1, 1), (2, 2), (3, 1), (3, 2), (3, 3)])
        grid = list(decode_keys(3, "matrix"))
        self.assertEqual(set(grid), {(i, j) for i in (1, 2, 3) for j in (1, 2, 3)})
        self.assertEqual(list(decode_keys(3, "entry")), [(0, 1), (1, 2), (2, 3)])

    def test_folding_and_order(self):
        state = checkpoint()
        w = torch.randn(3, 5)
        k = state["keys"][1]
        a, b = state["factors"][k]["all"]["branches"][0].values()
        bundle = fold(w, state, k, "ours", 4)
        for i in range(4):
            torch.testing.assert_close(bundle[i], w + b @ torch.diag(1+state["c"][1, i]) @ a)
        delta = b @ a
        for kind in ("fisher", "inflora", "mixed"):
            payload = ({k: dict(updates=[(a, b)])} if kind == "inflora" else state["factors"])
            by_call = fold(w, payload, k, kind, 4)
            for x in by_call:
                torch.testing.assert_close(x, w + delta)
        with self.assertRaises(ValueError):
            fold(w, state, k, "ours", 3)

    def test_native_round_trip(self):
        state = checkpoint()
        model = nn.ModuleDict({"q": nn.Linear(5, 3, bias=False), "v": nn.Linear(5, 3, bias=False)})
        model.eval().requires_grad_(False)
        be = SimpleNamespace(step=1, model=model,
                             targets=lambda: [Target(k, model, n) for n, k in zip(("q", "v"), state["keys"])])
        original = model.q
        with install_native(be, state, "ours", 4) as key:
            self.assertEqual(len(key), 64)
            self.assertIsInstance(model.q, Projection)
            bases = fold(original.weight, state, state["keys"][0], "ours", 4)
            for i in range(4):
                be.step = i+1
                x = torch.randn(2, 5)
                torch.testing.assert_close(model.q(x), x @ bases[i].T)
        self.assertIs(model.q, original)

    def test_fused_layer_has_right_call_and_untouched_keys(self):
        s = checkpoint()
        for model in ("ouro", "inkling"):
            module = nn.Linear(5, 9, bias=False).requires_grad_(False)
            attn = nn.Identity()
            widths = (3, 3, 3) if model == "ouro" else (3, 1, 1, 0, 1, 3)
            layout = Layout(0, attn, module, widths, model)
            base = module.weight.clone()
            worker = Worker([layout], 4)
            worker.load(s, "ours")
            for i in range(4):
                if model == "ouro":
                    layout.enter(None, (), dict(current_ut=i))
                else:
                    layout.enter(None, (), dict(pass_idx=i))
                a = fold(base[:3], s, s["keys"][0], "ours", 4)[i]
                v = fold(base[-3:], s, s["keys"][1], "ours", 4)[i]
                torch.testing.assert_close(module.weight, torch.cat([a,base[3:6],v]))
            self.assertEqual(worker.check(), 1)
            worker.load(None, "base")
            self.assertTrue(torch.equal(base, module.weight))
            with self.assertRaises(ValueError):
                layout.enter(None, (), {"current_ut": 1, "pass_idx": 1})

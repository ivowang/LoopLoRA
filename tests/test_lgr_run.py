import unittest
from types import SimpleNamespace

import torch
from torch import nn

from experiments.lgr.optim import candidate
from experiments.lgr.model import Bank, loss_grad, old_response, capture, measure, assemble
from experiments.lgr.train import stages, validate
from looplora.backends import Target


class Tiny:
    def __init__(self):
        self.model = nn.Module()
        self.model.emb = nn.Embedding(71, 10)
        self.model.proj = nn.Linear(10, 10)
        self.model.head = nn.Linear(10, 71)
        self.model.requires_grad_(False)
        self.tokenizer = SimpleNamespace(pad_token_id=0)

    def targets(self):
        yield Target('proj', self.model, 'proj')

    def hidden(self, ids, attention, depth):
        y = self.model.emb(ids)
        for self.step in range(1, depth+1):
            y = self.model.proj(y).tanh()
        return y

    def project(self, h):
        return self.model.head(h)


def row(j):
    y = [1, 5, 6, 12, j+19]
    return SimpleNamespace(ids=y, target_ids=y[-(1+j%3):])


class TestRun(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        self.backend = Tiny()
        self.rows = [row(j) for j in range(5)]
        self.bank = Bank(self.backend, width=10)
        self.w = self.bank.start(2)
        self.w.normal_(0., .03)

    def test_model_and_memory(self):
        refs = capture(self.bank, self.rows)
        self.assertEqual(len(refs), 5)
        g = torch.Generator().manual_seed(77)
        cost, grad, probe = old_response(self.bank, self.w, self.rows, refs, g)
        self.assertEqual(grad.shape, (5, 4, self.w.numel()))
        self.assertEqual(grad.shape, probe.shape)
        torch.testing.assert_close(cost, measure(self.bank, self.w, self.rows, refs))
        v = torch.randn_like(self.w)
        h = .001
        a = measure(self.bank, self.w+h*v, self.rows, refs)
        b = measure(self.bank, self.w-h*v, self.rows, refs)
        torch.testing.assert_close((a-b)/(2*h), grad.sum(1) @ v.flatten(), atol=1e-5, rtol=.005)
        for i, row_ in enumerate(self.rows):
            c, r, _ = old_response(self.bank, self.w, [row_], [refs[i]], g)
            torch.testing.assert_close(c, cost[i:i+1])
            torch.testing.assert_close(r, grad[i:i+1])
        saved = assemble({}, self.bank, self.w)
        self.bank.install(saved)
        torch.testing.assert_close(measure(self.bank, self.w*0., self.rows, refs), cost)
        self.bank.install({})
        torch.testing.assert_close(measure(self.bank, self.w*0., self.rows, refs), cost*0.)

    def test_ce_gradient(self):
        g, ce = loss_grad(self.bank, self.w, self.rows, False, 0)
        s, other = loss_grad(self.bank, self.w, self.rows, True, 0)
        self.assertTrue(abs(ce - other)<1e-5)
        torch.testing.assert_close(g.sum(0), s.sum(0))
        v = torch.randn_like(self.w)
        d = .001
        hi = loss_grad(self.bank, self.w+d*v, self.rows, False, 0)[1]
        lo = loss_grad(self.bank, self.w-d*v, self.rows, False, 0)[1]
        self.assertAlmostEqual((hi-lo)/(2*d), float(g.sum((0,1)) @ v.flatten()), delta=.0008)

    def test_solve_with_and_without_cross(self):
        steps = torch.tensor([[0.,.5],[1.,0.]])
        # Only these two old calls act, so old desired change is 0.5*a+b
        jac = torch.tensor([[[.5, 0.], [0., 1.]]])
        def calc(diag):
            return candidate(steps, -steps.sum(0), torch.zeros(1), jac*0, jac, 0., diag)
        move, info = calc(False)
        torch.testing.assert_close(move, torch.tensor([1.,-.5]), atol=1.e-5, rtol=1.e-5)
        self.assertAlmostEqual(info["gain"], .75, places=6)
        self.assertEqual(calc(True)[0].abs().sum().item(), 0.)

    def test_protocol(self):
        self.assertEqual(stages("fork"), [9])
        self.assertEqual(stages("stream"), list(range(2, 11)))
        with self.assertRaises(ValueError):
            stages("test")
        validate(9, 1600, 25600, 256000)
        with self.assertRaises(ValueError):
            validate(9, 1599, 25600, 256000)
        with self.assertRaises(ValueError):
            validate(8, 1600, 25599, 256000)


class TestDriver(unittest.TestCase):
    def test_recovery_and_prefix(self):
        from experiments.lgr.train import sliced, restore_memory, records, serialized
        from tempfile import TemporaryDirectory
        from pathlib import Path
        pairs = [(torch.randn(1,2), torch.randn(2,1)) for _ in range(3)]
        self.assertEqual(len(sliced({'w': {'updates': pairs}}, {'w': 2})['w']['updates']), 2)
        m = {(0,7): (torch.tensor([[7]]),torch.tensor([[.3]])), (1,8): (torch.tensor([[5]]),torch.tensor([[.1]]))}
        out = restore_memory(serialized(m))
        self.assertTrue(torch.equal(out[1,8][1], m[1,8][1]))
        with TemporaryDirectory() as folder:
            path = Path(folder)/'events.jsonl'
            path.write_text('{"g":1}\n{"g":2}\n{"g"')
            self.assertEqual(records(path, 0, 1), [dict(g=1)])
            with self.assertRaises(ValueError):
                records(path, 0, 3)
            with self.assertRaises(ValueError):
                records(path, 1, 2)

    def test_replay_and_rotation(self):
        from experiments.lgr.train import step
        from looplora.lgr import SplitAdam
        be = Tiny()
        bank = Bank(be, width=10)
        rows = [row(j) for j in range(8)]
        refs = capture(bank, rows[:2])
        for kind in ('tied','loop','sample','loop-sep','tied-sep','replay','plain'):
            w = bank.start(2)
            w.normal_(0., .025)
            opt = SplitAdam(4 if kind in ('loop','loop-sep','sample') else 1, w)
            rng = torch.Generator().manual_seed(66)
            x = step(kind, bank, w, opt, rows, rows[:2], refs, rng, retain=0, check=True)
            self.assertGreater(x['ce'], 0)
            self.assertEqual(opt.t, 1)
            self.assertTrue(torch.isfinite(w).all())
            state = (w.clone(), opt.state(), rng.get_state())
            ww, oo, rr = state[0].clone(), SplitAdam(len(opt.m), w, state[1]), torch.Generator().set_state(state[2])
            y = step(kind, bank, w, opt, rows, rows[:2], refs, rng, retain=0, check=False)
            z = step(kind, bank, ww, oo, rows, rows[:2], refs, rr, retain=0, check=False)
            self.assertTrue(torch.equal(w, ww))
            self.assertEqual(y, z)

    def test_stage_receipt(self):
        from unittest.mock import patch
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.lgr.train import write_stage, load_stage, get_work
        with TemporaryDirectory() as td:
            dest = Path(td)
            history = {'projection':dict(updates=[(torch.zeros(1,2),torch.ones(2,1))], subspace=None)}
            with patch('experiments.lgr.train.save',lambda path,state:torch.save(state,path)):
                write_stage(dest, 1, history, 'sig', 400, 6400, 8500)
            out = load_stage(dest, 1, 'sig')
            self.assertTrue(torch.equal(out['projection']['updates'][0][0], torch.zeros(1,2)))
            with self.assertRaises(ValueError):
                load_stage(dest, 1, 'different')
            with (dest/'stage-1.pt').open('ab') as f:
                f.write(b'corrupt')
            with self.assertRaises(ValueError):
                load_stage(dest, 1, 'sig')
            self.assertEqual(get_work('fork', 'loop', 256000, dest), dest/'fork'/'256000'/'loop')
            with self.assertRaises(ValueError):
                get_work('other', 'loop', 256000, dest)

    def test_direct_gradient_and_memory_bound(self):
        from experiments.lgr.preflight import direct, compare
        be = Tiny()
        bank = Bank(be, width=10)
        w = bank.start(2).normal_(0., .02)
        rows = [row(j) for j in range(6)]
        ref, value = direct(bank, w, rows)
        g, ce = loss_grad(bank, w, rows, False, 0)
        self.assertAlmostEqual(ce, value, places=6)
        self.assertLess(compare(g.sum((0,1)), ref), .0001)
        with self.assertRaises(ValueError):
            compare(g.sum((0,1)), -ref)

    def test_tally(self):
        from experiments.lgr.train import tally
        from experiments.loop_correction.train import digest
        data = [[row(0),row(1)]]
        groups = [[(0, 0), (0, 1)]]
        events = [dict(g=1,stage=1,rows=2,tokens=3,batch=digest(groups[0]),old_ids=[],ce=2.,norm=1.,motion=.03)]
        self.assertEqual(tally(events, groups, data, 1), (2,3))
        with self.assertRaises(ValueError):
            tally([dict(events[0],tokens=4)], groups, data, 1)
        with self.assertRaises(ValueError):
            tally(events, [groups[0][::-1]], data, 1)


class TestNearCancellation(unittest.TestCase):
    def test_tied_psd(self):
        from experiments.lgr.optim import paired_grams
        u = torch.tensor([[1., -2.], [-1., 2.+1e-11], [1., 2.]], dtype=torch.double)
        proj = torch.tensor([[[2.,1.,-3.],[8.,2.,6.]]], dtype=torch.double)
        projected = proj @ u
        full, merged = paired_grams(projected, False)
        collapsed = torch.stack((projected[:, :, 0], projected[:, :, 1]), -1).sum(1)
        torch.testing.assert_close(full, merged)
        torch.testing.assert_close(merged[0], torch.outer(collapsed[0], collapsed[0]))
        projected = u[None, :, :].mT
        full, merged = paired_grams(projected, True)
        self.assertGreater(float(merged[0,0,0]), 0.)
        self.assertAlmostEqual(float(merged[0,0,0]) / 1.e-22, 1., places=5)


class TestComplete(unittest.TestCase):
    def test_guard_committed(self):
        from experiments.lgr.train import sealed, write, digest
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as where:
            dest = Path(where)
            self.assertFalse(sealed(dest, 'test', 12800, 2))
            (dest/'events.jsonl').write_text('{"g":12801}\n{"g":12802}\n')
            write(dest/'complete.json', dict(signature='test',records=digest([dict(g=12801),dict(g=12802)]),g=12802))
            self.assertTrue(sealed(dest, 'test', 12800, 2))
            with self.assertRaises(ValueError):
                sealed(dest, 'test', 12800, 1)
            with self.assertRaises(ValueError):
                sealed(dest, 'test', 12799, 2)


class TestCancellation(unittest.TestCase):
    def test_competing_directions_preserve_tied_gain(self):
        from looplora.lgr import SplitAdam
        torch.set_num_threads(1)
        torch.manual_seed(17)
        raw = torch.randn(4,256)*.01
        raw -= raw.mean(0)*.99
        steps,_ = SplitAdam(4,torch.empty(256)).update(raw)
        steps *= .3/steps.sum(0).norm()
        probe = torch.randn(8,4,256)*.1
        cost = torch.rand(8)*.1
        h = torch.randn_like(probe)*cost[:,None,None].sqrt()*.1
        move, d = candidate(steps,raw.sum(0),cost,h,probe,.01,False)
        self.assertGreater(d['tied_gain'], 6.e-4)
        self.assertGreaterEqual(d['gain']+1.e-10,d['tied_gain'])
        self.assertAlmostEqual(-float(move @ raw.sum(0)), d['gain'], places=7)
        self.assertLessEqual(float(move.norm()), float(steps.double().sum(0).norm())+1.e-6)
        self.assertGreaterEqual(d['slack_min'],-1.e-7)

    def test_tiny_sum(self):
        v = torch.tensor([[1.,0.],[-1.,1.e-6]])
        h = torch.zeros(1,2,2)
        move, d = candidate(v,torch.tensor([0.,-1.]),torch.zeros(1),h,h,.01,False)
        self.assertAlmostEqual(d['gain'],1.e-6,places=10)
        torch.testing.assert_close(move, v.sum(0), atol=1.e-10, rtol=1.e-6)

    def test_adam_summed_direction_cancellation(self):
        from looplora.lgr import SplitAdam
        torch.manual_seed(17)
        raw = torch.randn(4, 256)*.01
        raw -= raw.mean(0)*.99
        steps,_ = SplitAdam(4,torch.empty(256)).update(raw)
        target,_ = SplitAdam(1,torch.empty(256)).update(raw.sum(0,keepdim=True))
        torch.testing.assert_close(steps.double().sum(0),target.double().sum(0),rtol=1.e-5,atol=1.e-9)

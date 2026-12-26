from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from experiments.lgr import finite
from looplora.lgr import Calls


class Toy:
    @contextmanager
    def activate(self, w, n):
        with Calls(w,4,n) as self.calls:
            yield self.calls
        self.calls = None


class TestInterventions(unittest.TestCase):
    def test_retain_only_verified_intermediate_states(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/'training'
            folder.mkdir()
            dest=Path(tmp)/'diagnostic'
            src=folder/'restart-013000.pt'
            src.write_bytes(b'test checkpoint')
            doc=dict(g=13000,sha=finite.sha(src),file=src.name,signature='sig')
            (folder/'tip.json').write_text(json.dumps(doc))
            finite.retain(folder,dest)
            self.assertTrue((dest/src.name).exists())
            self.assertEqual(json.loads((dest/src.with_suffix('.json').name).read_text()),doc)
            src.unlink()
            self.assertEqual((dest/src.name).read_bytes(),b'test checkpoint')
            src.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                finite.retain(folder,dest)

    def test_same_weight_except_one_call(self):
        w = torch.ones(1,2,2)
        bank = Toy()
        with finite.impulse(bank,w,2*w,2,3):
            x = torch.ones(2,1,2)
            y = [bank.calls.write(0,d,x)[0,0,0].item() for d in (1,2,3,4)]
            self.assertEqual(y,[2.,2.,8.,2.])
        self.assertIsNone(bank.calls)
        with self.assertRaises(ValueError):
            with finite.impulse(bank,w,2*w,2,0):
                pass

    def test_actual_changes_and_cancellation(self):
        r = [torch.tensor([1.,2.]),torch.tensor([.3,0.])]
        p = [torch.tensor([1.,1.]),torch.tensor([.5,.1])]
        change = finite.drift(r,p)
        self.assertEqual(change['exact_linear'][0],-4)
        self.assertEqual(change['exact_square'][0],1)
        self.assertAlmostEqual(sum(change[k][1] for k in ('exact_linear','exact_square')),.5**2+.1**2-.3**2)
        old = torch.zeros(1)
        d = finite.cross([old],[old+1],[[old+2],[old-1],[old+1],[old-1]])
        self.assertEqual(d['joint'],[1.])
        self.assertEqual(d['separate'],[7.])
        self.assertEqual(d['remainder'],[0.])
        with self.assertRaises(ValueError):
            finite.cross([old],[old+1],[[old],[old]])

    def test_frozen_dev_panel_has_no_repeats(self):
        a = [finite.dev_index(i) for i in range(64)]
        self.assertEqual(a,[finite.dev_index(i) for i in range(64)])
        self.assertEqual(sorted(v for row in a for i,v in row if i==8),list(range(256)))
        for old in range(8):
            self.assertEqual(len({v for row in a for i,v in row if i==old}),64)
        with self.assertRaises(ValueError):
            finite.dev_index(64)

    def test_counterfactual_replay_must_match_the_training_event(self):
        initial = dict(g=13001,ce=.45,gain=.1,tied_gain=.05,risk=[.9,1.],
                       predicted=[.89,.99],motion=.3,scale=1.,alpha=[.1,.1],norm=.8,
                       raw_gain=.4,solver_fallback=0,checks=False,radius=1.)
        finite.verify(initial,dict(initial))
        for change in [dict(g=13002),dict(gain=.09),dict(tied_gain=.06),dict(ce=.46),
                      dict(motion=0.),dict(predicted=[.8,.9]),dict(risk=[.1,.3])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                finite.verify(initial,dict(initial,**change))

    def test_replay_original_tiny_steps_without_applying_the_alternatives(self):
        from test_lgr_run import Tiny, row
        import copy
        t = finite.train
        torch.manual_seed(60)
        torch.set_num_threads(1)
        b = Tiny()
        bank = finite.model.Bank(b,width=10)
        data = [[row((i+j)%32) for j in range(256)] for i in range(9)]
        order = [list(range(32)) for _ in range(9)]
        ids = finite.memory.selection(order,8)
        refs = {(i,j):v for i,js in enumerate(ids)
                for j,v in zip(js,finite.model.capture(bank,[data[i][j] for j in js]))}
        w = bank.start(9)
        w.normal_(0.,.02)
        gen = torch.Generator().manual_seed(33)
        opt = finite.SplitAdam(4,w)
        for _ in range(200):
            opt.update(torch.randn_like(opt.m))
        tip = dict(w=w.clone(),rng=gen.get_state(),opt=copy.deepcopy(opt.state()),completed=8,
                   memory=t.serialized(refs))
        events,groups = [None]*200,[None]*200
        for j in range(200,216):
            g = [(8,j),(8,j+1)]
            old_ids = list(enumerate(finite.memory.sample(ids,j)))
            old = [data[i][v] for i,v in old_ids]
            stat = t.step('loop',bank,w,opt,[data[i][v] for i,v in g],old,[refs[x] for x in old_ids],
                          gen,retain=0,check=(j+1)%16==0)
            groups.append(g)
            events.append(dict(stat,batch=t.digest(g),g=12801+j,old_ids=[v for _,v in old_ids],
                               checks=(j+1)%16==0))
        with patch.object(t,'RETAIN',0),patch('builtins.print'):
            results=finite.replay(bank,tip,events,groups,order,data,data,200)
        self.assertEqual(len(results),16)
        self.assertTrue(all(set(r['updates'])==set(finite.MODES) for r in results))
        self.assertEqual([r['scale'] for r in results],[r['scale'] for r in events[200:]])

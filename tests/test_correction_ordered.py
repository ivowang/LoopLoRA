"""The peer must reproduce a serial optimizer step, including a non-divisible final group."""
import unittest
import torch

from test_correction_trainer import toy
from experiments.loop_correction.learn import Trainer, grads
from experiments.loop_correction.ordered import OrderedTrainer, split_at, suffix, layout


class Peer:
    def __init__(self, corrupt=False):
        e,_ = toy()
        self.t = Trainer(e)
        self.corrupt = corrupt
        self.layout = layout(self.t)
        self.requests = []

    def send(self, payload):
        self.requests.append(payload)

    def receive(self):
        idx,items,denominator,retain,weights = self.requests[-1]
        reply = suffix(self.t,items,denominator,retain,weights)
        if self.corrupt:
            reply[0][1][0] += 1.
        return idx,reply


class Ordered(unittest.TestCase):
    def test_individual_returned_gradients_and_unequal_counts(self):
        ref,items = toy()
        other,_ = toy()
        peer = Peer()
        a,b = Trainer(ref), OrderedTrainer(other,peer=peer)
        for x,y in zip(a.cs,b.cs):
            with torch.no_grad():
                x[0].add_(.037)
                x[1].sub_(.037)
                y.copy_(x)
        for n in (1,4,13,20):
            rows = items[:n]
            refstep = a.step(rows)
            step = b.step(rows)
            self.assertEqual(refstep['ce'],step['ce'])
            self.assertTrue(torch.equal(grads(ref.params+a.cs),grads(other.params+b.cs)))
            self.assertTrue(torch.equal(a.theta(),b.theta()))
            self.assertEqual(step['peer_micro'],refstep['micro']-split_at(refstep['micro']))
            for x,y in zip(a.e.params,b.e.params):
                for field in ('exp_avg','exp_avg_sq','step'):
                    self.assertTrue(torch.equal(a.e.opt.state[x][field],b.e.opt.state[y][field]))
        self.assertEqual(len(peer.requests),3)

    def test_a_bad_peer_cannot_advance_first_update(self):
        e,rows=toy()
        t=OrderedTrainer(e,peer=Peer(corrupt=True))
        before=t.theta()
        with self.assertRaises(ArithmeticError):
            t.step(rows)
        self.assertTrue(torch.equal(before,t.theta()))
        self.assertFalse(e.opt.state)

    def test_layout_guard(self):
        e,_=toy()
        peer=Peer()
        peer.layout="bad"
        with self.assertRaises(ValueError):
            OrderedTrainer(e,peer=peer)

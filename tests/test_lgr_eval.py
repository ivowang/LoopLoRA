import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from experiments.lgr.evaluate import candidate_stage, wanted
from experiments.lgr.tracking import series
from experiments.lgr.train import digest, write, write_stage


class TestReview(unittest.TestCase):
    def test_control_paths_cannot_collide_with_the_rank_growing_plain_arm(self):
        from experiments.lgr.evaluate import ARMS, deployment
        from experiments.lgr.train import ARMS as trained
        self.assertEqual(ARMS, trained)
        self.assertEqual(deployment('control','serial'),('serial','plain'))
        self.assertEqual(deployment('stream','plain'),('stream-plain','inflora'))
        self.assertEqual(deployment('fork','plain'),('fork-plain','inflora'))
        for key in ('inflora','fisher','mixed'):
            self.assertEqual(deployment('control',key),(key,key))
        for mode,arm in [('control','plain'),('stream','serial'),('fork','mixed'),('control','../')]:
            with self.assertRaises(ValueError):
                deployment(mode,arm)

    def test_mixed_has_no_fake_diagonal(self):
        self.assertEqual(wanted('control', None, 'mixed'),[10])
        self.assertEqual(wanted('control', None, 'serial'),list(range(1,11)))
        with self.assertRaises(ValueError):
            wanted('control',[9],'mixed')

    def test_scope(self):
        self.assertEqual(wanted("fork", None), [8,9])
        self.assertEqual(wanted("stream", [4,5]), [4,5])
        with self.assertRaises(ValueError):
            wanted("fork", [1,2])
        with self.assertRaises(ValueError):
            wanted("stream", [0])
        with self.assertRaises(ValueError):
            wanted("stream", [3,3])

    def test_checkpoint(self):
        from unittest.mock import patch
        with TemporaryDirectory() as folder:
            base = Path(folder)
            doc = dict(tag="ouro-crg", budget=256000, arm='loop', scope='fork', depth=4, schedule='ourkey')
            sig = digest(doc)
            write(base/'manifest.json',doc)
            # The atomic writer is supplied by the frozen external training tree.
            with patch('experiments.lgr.train.save',lambda path,state:torch.save(state,path)):
                write_stage(base,9,dict(p=torch.ones(2)),sig,14400,230400,4313616)
            w, key = candidate_stage(base, 'fork', 'loop', 256000, 9, 'ourkey')
            self.assertTrue(w['p'].sum() == 2)
            self.assertEqual(len(key),64)
            with self.assertRaises(ValueError):
                candidate_stage(base, 'fork', 'loop', 256000, 9, 'wrong')
            with self.assertRaises(ValueError):
                candidate_stage(base, 'fork', 'tied', 256000, 9, 'ourkey')
            with (base/'stage-9.pt').open('ab') as f:
                f.write(b'extra')
            with self.assertRaises(ValueError):
                candidate_stage(base, 'fork', 'loop', 256000, 9, 'ourkey')

    def test_sealed(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            cfg = dict(scope='fork',budget=256000,total_steps=1600)
            write(p/'manifest.json', cfg)
            row = dict(g=12801,ce=1.,norm=1.,motion=.1,stage=9,old_tokens=8,effective_rank=1.8,risk=[.05,.1],old_ids=[1000,2000])
            (p/'events.jsonl').write_text(json.dumps(row)+'\n{"g"')
            self.assertEqual(series(p), {})
            write(p/'tip.json', dict(g=12801,signature=digest(cfg)))
            self.assertEqual(series(p)['step-12801']['train/ce'], 1.)
            self.assertNotIn('old_ids', str(series(p)))
            write(p/'tip.json',dict(g=12802,signature=digest(cfg)))
            with self.assertRaises(ValueError):
                series(p)

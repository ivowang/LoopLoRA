import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from types import SimpleNamespace

from experiments.loop_adam import evaluate as ev


def write(path,obj):
    path.write_text(json.dumps(obj))


class EvaluationTests(unittest.TestCase):
    def test_decoder_locked_to_prior_experiment(self):
        import gzip
        record=Path(__file__).resolve().parents[1]/"experiments/lgr/records/256000/stream-loop.json.gz"
        decoder=json.loads(gzip.decompress(record.read_bytes()))["decoder"]
        self.assertEqual(ev.decoder_id(decoder),ev.digest(decoder))
        with self.assertRaises(ValueError):
            ev.decoder_id(dict(decoder,vllm="changed"))

    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)/'inflora-loop'
        self.folder.mkdir()
        self.key='k'
        self.plan=SimpleNamespace(key=self.key,cal=[list(range(128))]*10)
        cfg=dict(arm=self.folder.name,host="inflora",mode="loop",tag="ouro-crg",budget=256000,
                 seed=101,depth=4,rank=8,lr=.0005,total_steps=16000,schedule=self.key)
        write(self.folder/'manifest.json',cfg)
        self.sig=ev.digest(cfg)
        self.path=self.folder/'stage-2.pt'
        self.path.write_bytes(b'weight')
        self.item=dict(signature=self.sig,stage=2,g=3200,examples=51200,tokens=176608,
                       optimizer_step=1600,weights=ev.sha(self.path),calibration=ev.digest(self.plan.cal[1]))
        write(self.path.with_suffix('.json'),self.item)
        write(self.folder/'tip.json',dict(signature=self.sig,g=3200))
        write(self.folder/'boundary-2.json',dict(signature=self.sig,stage=2,history_questions=1600))

    def test_commit_before_read(self):
        self.assertEqual(ev.stage(self.folder,self.plan,2),self.item)
        write(self.folder/'tip.json',dict(signature=self.sig,g=3199))
        with self.assertRaises(ValueError):
            ev.stage(self.folder,self.plan,2)

    def test_invalid_metadata(self):
        for k,v in [('examples',1),('tokens',9),('stage',1),('g',0),('optimizer_step',3200),
                    ('weights','changed'),('calibration',None),('signature','other')]:
            write(self.path.with_suffix('.json'),dict(self.item,**{k:v}))
            with self.assertRaises(ValueError):
                ev.stage(self.folder,self.plan,2)

    def test_tampered_boundary(self):
        write(self.folder/'boundary-2.json',dict(signature=self.sig,stage=2,history_questions=128))
        with self.assertRaises(ValueError):
            ev.stage(self.folder,self.plan,2)

    def test_requested_stages(self):
        self.assertEqual(ev.wanted("base",None),[0])
        self.assertEqual(ev.wanted("lora-adam",None),list(range(1,11)))
        for arm,stages in [('unknown',None),('lora-adam',[2,2]),('inflora-loop',[0])]:
            with self.assertRaises(ValueError):
                ev.wanted(arm,stages)

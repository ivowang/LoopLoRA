from pathlib import Path
import tempfile
import unittest
import torch
from experiments.loop_adam.snapshots import steps, persist, restore


class Snapshots(unittest.TestCase):
    def test_roundtrip_de_duplicates_history(self):
        self.assertEqual(len(steps()),27)
        self.assertEqual(steps()[0],2000)
        self.assertEqual(steps()[-1],15600)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            for g in (2000,2400,2800):
                data=dict(g=g,signature="k",native=dict(memory={1:torch.ones(2),2:torch.zeros(10,0)},optimizer={"g":g}),
                          custom=dict(history=dict(count=1,c=torch.ones(2)),m=torch.tensor(g)))
                persist(path,data)
                restored=restore(path,g,"k")
                self.assertEqual(restored["custom"]["m"],g)
                self.assertEqual(restored["native"]["optimizer"]["g"],g)
                self.assertTrue(torch.equal(restored["custom"]["history"]["c"],torch.ones(2)))
            self.assertEqual(len(list(path.glob("*.pt"))),4)
            with self.assertRaises(ValueError):
                restore(path,2400,"bad")
            with self.assertRaises(ValueError):
                persist(path,dict(data,g=3600))
            (path/"state-2400.pt").write_bytes(b"mutated")
            with self.assertRaises(ValueError):
                restore(path,2400,"k")
            (path/'history-2.pt').write_bytes(b'mutated')
            with self.assertRaises(ValueError):
                persist(path,data)

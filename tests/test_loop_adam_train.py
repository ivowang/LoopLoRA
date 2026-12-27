import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from experiments.loop_adam import train as t


class HostTest(unittest.TestCase):
    def test_restart_guard(self):
        from experiments.loop_adam.guard import should_run
        with TemporaryDirectory() as directory:
            folder=Path(directory)
            self.assertTrue(should_run(folder,0))
            (folder/"restart-000005.pt").touch()
            with self.assertRaises(ValueError):
                should_run(folder,0)
            (folder/"tip.json").write_text(json.dumps({"g":5}))
            self.assertFalse(should_run(folder,5))
            self.assertFalse(should_run(folder,1))
            self.assertTrue(should_run(folder,0))
            self.assertTrue(should_run(folder,6))
            (folder/"tip.json").write_text(json.dumps({"g":16000}))
            self.assertTrue(should_run(folder,16000))

    def test_runner(self):
        body = Path(t.__file__).with_name("run.sh").read_text()
        self.assertEqual(body.count(' -m "experiments.loop_adam.$module"'), 2)

    def test_host_and_schedule(self):
        self.assertEqual(t.configuration("lora","adam",t.SCHEDULE,{})["lr"], .0003)
        self.assertEqual(t.configuration("inflora","adam",t.SCHEDULE,{})["lr"], .0005)
        for args in (("lora","foo",t.SCHEDULE), ("other","adam",t.SCHEDULE), ("lora","adam","bad")):
            with self.assertRaises(ValueError):
                t.configuration(*args,{})

    def test_export_single_pair_and_freeze(self):
        a,b = torch.randn(2,3),torch.randn(3,2)
        weights = {"q":{"all":{"branches":[dict(a=a,b=b)]}}}
        packed = t.export(weights, True)
        self.assertIs(t.export(packed, False), packed)
        aa, bb = packed["q"]["updates"][0]
        self.assertTrue(torch.equal(bb @ aa, b @ a))
        weights["q"]["all"]["branches"].append(dict(a=a,b=b))
        with self.assertRaises(ValueError):
            t.export(weights,True)

    def test_committed_records_only(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"events.jsonl"
            r = [{"g":1,"stage":1},{"g":2,"stage":1}]
            path.write_text("".join(json.dumps(x)+"\n" for x in r)+"partial")
            tip = {"records":t.digest(r),"g":2}
            self.assertEqual(t.restore_events(path,tip),r)
            self.assertEqual(len(path.read_text().splitlines()),2)
            with self.assertRaises(ValueError):
                t.restore_events(path,dict(tip,records="other"))
            path.write_text(json.dumps(r[1])+"\n")
            with self.assertRaises(ValueError):
                t.restore_events(path,tip)

    def test_cumulative_budget(self):
        task={"end":1600,"tokens":12345}
        t.check_boundary(task,1,1600,25600,12345,1600,True)
        t.check_boundary(dict(task,end=3200),2,3200,51200,12345,1600,False)
        for patch in ({"g":1599},{"tokens":12346},{"examples":25599},{"clock":0}):
            kwargs=dict(g=1600,examples=25600,tokens=12345,clock=1600,plain=True)
            with self.assertRaises(ValueError):
                t.check_boundary(task,1,**dict(kwargs,**patch))

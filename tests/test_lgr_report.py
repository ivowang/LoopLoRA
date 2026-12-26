import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from test_lgr_metrics import fixture, set_pass
from experiments.lgr import report


class TestOfflineReport(unittest.TestCase):
    def test_byte_stable_report_and_no_invented_scores(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            inp = base/'records'/'256000'
            out = base/'report'
            inp.mkdir(parents=True)
            paper = base/'paper.md'
            paper.write_text('one\n<!-- lgr-results -->\nold\n<!-- /lgr-results -->\ntwo')
            for name in ('mixed','inflora'):
                data = fixture('control',name,256)
                set_pass(data,10,1,[1]*128+[0]*128)
                data['training'] = dict(source='stub')
                for c in data['cells']:
                    c.update(tokens=[1]*256,valid=[1]*256,length=[0]*256,elapsed=1.)
                (inp/f'{name}.json.gz').write_bytes(gzip.compress(json.dumps(data).encode()))
            def build():
                report.run(inp.parent,256000,out,paper)
                return {p.name:p.read_bytes() for p in (list(out.glob('*.*'))+[paper])}
            outputs = build()
            self.assertEqual(outputs,build())
            self.assertTrue(paper.read_text().startswith('one\n<!-- lgr-results -->\n'))
            self.assertTrue(paper.read_text().endswith('<!-- /lgr-results -->\ntwo'))
            with (out/'cells.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),110)
            self.assertEqual(sum(r['method']=='mixed' for r in rows),10)
            with (out/'stream.csv').open() as f:
                rows = {r['method']:r for r in csv.DictReader(f)}
            self.assertEqual(rows['mixed']['A'],'')
            self.assertEqual(float(rows['mixed']['P']),5)
            self.assertEqual(float(rows['inflora']['P']),5)

    def test_reject_unfinished_publication(self):
        with self.assertRaises(ValueError):
            report.replace('<!-- lgr-results -->\n','abc')

    def test_time_and_cost_are_counted_from_stage_blocks(self):
        stages = [dict(anchor=True),dict(probes=[2,5,3],task=[3,7,4],checks=[4,10,6],teachers=[1,2,1])]
        work = dict(stages=stages,completion=dict(tokens=4,old_tokens=3,examples=3,old_examples=2,
                                                  elapsed=3600.,peak=30000000000,steps=2),
                    swanlab=dict(records=1,scalars=5))
        r = report.training_cost('fork-loop',work)
        self.assertEqual(r['extra_rows'],7)
        self.assertEqual(r['extra_input'],17)
        self.assertEqual(r['extra_targets'],10)
        self.assertEqual(r['task_targets'],4)
        self.assertEqual(r['hours'],1.)
        work['completion']['old_tokens'] += 1
        with self.assertRaises(ValueError):
            report.training_cost('fork-loop',work)

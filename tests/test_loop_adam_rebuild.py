import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.loop_adam import rebuild


class RebuildTests(unittest.TestCase):
    def test_evaluation_receipt_binds_config_and_complete_series(self):
        from experiments.loop_adam.score_tracking import digest,score_series
        stages=score_series({m:[[0]*10 for _ in range(10)] for m in rebuild.report.MODES},
                           [f't{i}' for i in range(10)])
        cfg=dict(host='lora',series=digest(stages),seed=101)
        receipt=dict(name='loop-adam-lora-scores-256k',state='FINISHED',project='loora',
                     metrics=65,scalars=645,series=digest(stages),signature=digest(cfg),
                     run_id='looplora_'+hashlib.sha256(digest(cfg).encode()).hexdigest()[:20])
        self.assertEqual(rebuild.check_receipt('lora',cfg,stages,receipt),645)
        for patch in [dict(state='RUNNING'),dict(scalars=644),dict(series='other'),dict(run_id='wrong')]:
            with self.assertRaisesRegex(ValueError,'receipt'):
                rebuild.check_receipt('lora',cfg,stages,receipt | patch)
        with self.assertRaisesRegex(ValueError,'receipt'):
            rebuild.check_receipt('lora',cfg | dict(seed=0),stages,receipt)
        stages['step-1600']['seen/loop']=12.5
        with self.assertRaisesRegex(ValueError,'receipt'):
            rebuild.check_receipt('lora',cfg,stages,receipt)

    def test_compare_uses_contents_and_both_file_lists(self):
        with TemporaryDirectory() as name:
            old=Path(name)/'published'
            new=Path(name)/'rebuilt'
            for d in (old,new):
                (d/'figures').mkdir(parents=True)
                (d/'README.md').write_text('report')
                (d/'scores.csv').write_text('1,2')
            (old/'figures'/'output.png').write_bytes(b'png')
            self.assertEqual(rebuild.compare(old,new,False),2)
            with self.assertRaisesRegex(ValueError,'figures/output.png'):
                rebuild.compare(old,new,True)
            (new/'scores.csv').write_text('2,1')
            (new/'extra.csv').write_text('1')
            (old/'missed.md').write_text('1')
            for filename in ('scores.csv','extra.csv','missed.md'):
                with self.assertRaisesRegex(ValueError,filename):
                    rebuild.compare(old,new,False)

    def test_does_not_overwrite_existing_outputs(self):
        with TemporaryDirectory() as name:
            out=Path(name)/'results'
            out.mkdir()
            file=out/'scores.csv'
            file.write_text('untouched')
            with self.assertRaises(FileExistsError):
                rebuild.build(out,False)
            self.assertEqual(file.read_text(),'untouched')

    def test_rejects_partial_motion_records(self):
        from experiments.loop_adam.report import ORDER
        complete=dict(arms=list(ORDER),through=10)
        rebuild.check_scope(complete)
        for patch in (dict(through=2),dict(arms=ORDER[:-1]),dict(arms=list(ORDER)+[ORDER[0]])):
            with self.assertRaisesRegex(ValueError,'motion'):
                rebuild.check_scope(complete | patch)

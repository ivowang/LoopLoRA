import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch

from experiments.lgr import stream_memory as sm, model, memory
from test_lgr_metrics import fixture
from test_lgr_run import Tiny, row


class TestStreamMemory(unittest.TestCase):
    def test_partition_subsets_follow_task_introduction_and_final_cache(self):
        order = [list(range(1600))*16]*10
        groups = sm.groups(order)
        self.assertEqual(len(groups),9)
        self.assertEqual([sum(len(p[j]) for p in groups) for j in range(3)],[256,466,13678])
        self.assertFalse(groups[-1][1])
        for i,(keep,released,rest) in enumerate(groups):
            self.assertEqual(keep,memory.selection(order,9)[i])
            self.assertEqual(keep+released,memory.selection(order,i+1)[i])
            self.assertEqual(sorted(keep+released+rest),list(range(1600)))
        with self.assertRaises(ValueError):
            sm.groups([list(range(1599))*16 for _ in range(9)])

    def test_teacher_reconstruction_catches_changed_buckets_or_mass(self):
        torch.set_num_threads(1)
        torch.manual_seed(9)
        bank=model.Bank(Tiny(),width=10)
        data=[row(i) for i in range(19)]
        saved=model.capture(bank,data[:13])
        memo={(3,i):pair for i,pair in enumerate(saved[:7])}
        entries=sm.references(bank,data,[*range(7)],13,3,memo)
        self.assertEqual(len(entries),19)
        for j in (0,1):
            bad={k:(a.clone(),b.clone()) for k,(a,b) in memo.items()}
            bad[3,1][j][0,0]+=1
            with self.assertRaises(ValueError):
                sm.references(bank,data,[*range(7)],13,3,bad)

    def test_same_batch_order_including_short_tail_on_each_side_of_boundary(self):
        torch.manual_seed(17)
        bank=model.Bank(Tiny(),width=10)
        data=[row(i) for i in range(32)]
        original=bank.logits
        seen=[]
        def sensitive(batch):
            logits,targets=original(batch)
            seen.append(len(batch.ids))
            logits[:,0]+=len(batch.ids)/4.
            return logits,targets
        bank.logits=sensitive
        refs=sm.references(bank,data,[0,1],13,2,None)
        from experiments.lgr import coverage
        self.assertGreater(max(coverage.measure(bank,data,refs)),.001)
        seen.clear()
        self.assertEqual(max(sm.matched(bank,data,refs,13)),0.)
        self.assertEqual(seen,[12,1,12,7])
        self.assertGreater(max(sm.matched(bank,data,refs,14)),.001)
        with self.assertRaises(ValueError):
            sm.matched(bank,data,refs[:-1],13)

    def test_dev_flips_are_joined_only_to_originally_correct(self):
        x=np.array([.011,.009,.0001,.9,.011,.01])
        v=sm.failures(x,[1,1,0,0,1,1],[0,1,1,0,1,0])
        self.assertEqual(v,dict(solved=4,lost=2,above=2,lost_above=1))
        with self.assertRaises(ValueError):
            sm.failures(x[:-1],[1]*6,[0]*6)

    def test_identical_logits_use_identical_precision_at_the_cutoff(self):
        from experiments.lgr import coverage
        z=torch.randn(1,42,generator=torch.Generator().manual_seed(4))
        bank=model.Bank(Tiny(),width=10)
        data=[row(2)]*24
        bank.logits=lambda batch:(z.repeat(3*len(batch.ids),1),torch.tensor(data[0].target_ids*len(batch.ids)))
        teacher=sm.references(bank,data,[],12,0,None)
        z[0,0]+=1.798325715586543
        original=sm.matched(bank,data,teacher,12)
        other=coverage.measure(bank,data,teacher)
        self.assertAlmostEqual(original[0],.01,places=7)
        self.assertEqual(original,other)

    def test_unequal_cohort_size_does_not_weight_the_score(self):
        rows=[dict(panel='active',j=i+1,n=i+1,mean1=i+1,absolute=i+1,sensitivity=.2) for i in range(9)]
        val=sm.pool(rows,'active')
        self.assertEqual(val['n'],45)
        self.assertEqual(val['mean1'],5.)
        self.assertEqual(val['rate'],100.)
        with self.assertRaises(ValueError):
            sm.pool(rows[:-1],'active')

    def test_slot_counts_include_last_task_no_eviction(self):
        self.assertEqual(sm.split_sizes(1),(29,227,1344,256))
        self.assertEqual(sm.split_sizes(9),(28,0,1572,256))
        self.assertEqual(sum(sm.split_sizes(4)),1856)
        with self.assertRaises(ValueError):
            sm.split_sizes(10)

    def test_census_joins_the_held_out_scores_and_checks_all_counts(self):
        before=dict(risk=[0.]*1856,exact=[1]*1856,sensitivity=[.45]*1856,target=[1.]*1856)
        steps=[dict(exit=before,end=[.1]*1600+[.02]*64+[.01]*192,
                    alternate_end=[0.]*1856,alternate_self=[0.]*1856) for _ in range(9)]
        payload=dict(method='stream-loop',verified=256,rows=steps)
        payload['seal']=sm.digest(payload)
        record=dict(method='stream-loop',tasks=list('abcdefghij'),cells=[
            {'k':k,'position':i,'pass':[int(k==i)]*256} for i in range(1,10) for k in (i,10)])
        rows=sm.detail(payload,record)
        self.assertEqual(len(rows),35)
        self.assertEqual(sum(r['n'] for r in rows),16704)
        self.assertEqual([r['lost_above'] for r in rows if r['panel']=='dev'],[64]*9)
        self.assertEqual(sm.layout_row('stream-loop',rows)[-1],64*9)
        self.assertEqual(sum(r['absolute'] for r in rows if r['panel']!='dev'),14400)
        self.assertEqual(sm.pool(rows,'released')['n'],466)
        payload['rows'][0]['end'].pop()
        with self.assertRaisesRegex(ValueError,'Changed stream readout'):
            sm.detail(payload,record)
        payload.pop('seal')
        payload['seal']=sm.digest(payload)
        with self.assertRaisesRegex(ValueError,'Missing old prompts'):
            sm.detail(payload,record)

    def test_report_waits_for_every_group_and_checks_the_anchor(self):
        def write(path,obj):
            path.write_bytes(gzip.compress(json.dumps(obj).encode(),mtime=0))

        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(sm.section(root,root),[])
            initial=dict(risk=[0.]*1856,exact=[1]*1856,sensitivity=[.3]*1856,target=[1.]*1856)
            for name in sm.METHODS:
                control=name=='inflora'
                record=fixture('control' if control else 'stream',name.removeprefix('stream-'),256)
                path=root/(name+'.json.gz')
                write(path,record)
                source=dict(code=sm.sha(sm.__file__),source=sm.sha(path),cohorts='same',method=name,
                            reader=sm.sha(sm.HERE/'coverage.py'),inputs=list(range(9)),
                            verified=0 if control else 256,rows=[dict(exit=initial,end=[.02]*1856,
                            alternate_self=[0.]*1856,alternate_end=[.01]*1856)]*9)
                source['seal']=sm.digest(source)
                write(root/('memory-'+name+'.json.gz'),source)
            self.assertTrue(sm.section(root,root))
            with (root/'stream-memory.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),20)
            self.assertEqual(sum(int(r['n']) for r in rows),5*16704)
            with (root/'stream-memory-tasks.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),175)
            source['inputs'][-1]=-1
            source.pop('seal')
            source['seal']=sm.digest(source)
            write(root/'memory-inflora.json.gz',source)
            with self.assertRaisesRegex(ValueError,'Different cache partitions'):
                sm.section(root,root)
            write(root/'inflora.json.gz',{})
            with self.assertRaisesRegex(ValueError,'Changed source'):
                sm.section(root,root)

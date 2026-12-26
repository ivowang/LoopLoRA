import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch

from experiments.lgr import memory, protection as study, protection_report as report
from looplora.training import Encoded
from test_lgr_metrics import fixture,set_pass


class TestDecisions(unittest.TestCase):
    def test_offline_report_binds_all_evaluations_and_old_anchors(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            def dump(name,record):
                data=gzip.compress(json.dumps(record).encode(),mtime=0)
                (folder/(name+'.json.gz')).write_bytes(data)
                return sha256(data).hexdigest()
            zero=[0.0]*32
            anchors=dict(before=[zero]*8,after=[zero]*8)
            data=dict(signature='a',records={},after={},before=[dict(train=zero,dev=[.1]*256)]*8,
                      frozen=dump('single-step',dict(signature='a',anchors=anchors)))
            for name in study.METHODS:
                obj=fixture('control','inflora',256) if name=='inflora' else fixture('fork',name[5:],256)
                after=[]
                for i in range(8):
                    set_pass(obj,8,i+1,[1]+[0]*255)
                    record=dict(first=1,agree=True,threshold=0.,at_first=.08,risk=.06,
                                path_match=True,torch_unchanged=False)
                    after.append(dict(train=zero,dev=[.04]*256,answers={'0':record}))
                data['records'][name]=dump(name,obj)
                data['after'][name]=after
            dump('protection',data)
            report.render(folder,folder)
            with (folder/'protection.csv').open() as src:
                rows=list(csv.DictReader(src))
            self.assertEqual(len(rows),8)
            # All eight tasks have exactly the same before panel. Its sum times
            # eight is exact in binary, even across Python versions of sum().
            expected=8*float(np.array([.1]*256).sum())
            self.assertEqual({float(r['dev_before']) for r in rows},{expected})
            self.assertEqual({r['dev_n'] for r in rows},{'2048'})
            self.assertEqual({r['lost_below_limit'] for r in rows},{'8'})
            self.assertEqual({r['lost_below_abs'] for r in rows},{'0'})
            data['after']['inflora'][0]['answers']['0']['threshold']=.001
            dump('protection',data)
            with self.assertRaises(ValueError):
                report.render(folder,folder)
            data['after']['inflora'][0]['answers']['0']['threshold']=0.
            dump('protection',data)
            dump('inflora',{'changed':True})
            with self.assertRaises(ValueError):
                report.render(folder,folder)

    def test_reference_and_correct_noncanonical_paths_use_different_labels(self):
        class Tokenizer:
            bos_token_id = None
            eos_token_id = 10

            def encode(self,s,add_special_tokens):
                return [int(s)]
        src = [dict(prompt='1',target='2') for _ in range(3)]
        generated = [[2,10],[4,10],[3,10]]
        rows,indices=study.encoded(src,[[1]]*3,generated,[1,1,0],Tokenizer())
        self.assertEqual(indices,{0:0,1:3})
        self.assertEqual(rows[1].target_ids,[2,10])
        self.assertEqual(rows[3],Encoded([1,4,10],[4,10]))
        with self.assertRaises(ValueError):
            study.encoded(src,[[1],[1],[0]],generated,[1,1,0],Tokenizer())

    def test_paired_top_buckets_match_direct_reference_and_actual_response(self):
        class Tiny:
            def __init__(self,z):
                self.z=z

            def pack(self,rows):
                return rows

            def logits(self,rows):
                return (torch.cat([self.z[x.ids[0]] for x in rows]),
                        torch.tensor([t for x in rows for t in x.target_ids]))
        g=torch.Generator().manual_seed(51)
        rows=[Encoded([i,2],[2]*(1+i%3)) for i in range(11)]
        def make():
            return Tiny([torch.randn((len(r.target_ids),39),generator=g) for r in rows])
        q,p,y=make(),make(),make()
        refs=study.describe(q,rows)[2]
        _,_,entry=study.describe(p,rows,refs)
        risk,chosen,post=study.describe(y,rows,refs,entry)
        for j,z in enumerate(y.z):
            dist=memory.residual(z,*refs[j]).square().sum(1).mean()
            self.assertAlmostEqual(float(dist),risk[j],places=5)
            self.assertEqual(chosen[j],z.argmax(-1).tolist())
            self.assertTrue(torch.equal(post[j][0],entry[j][0]))
            self.assertTrue(torch.allclose(post[j][1],memory.phi(memory.buckets(z,entry[j][0]))))

    def test_token_flip_is_possible_below_mean_threshold(self):
        x = np.tile([.51,.49,0.],(40,1))
        y = x.copy()
        y[3] = [.49,.51,0.]
        old = [4]*40
        new = old.copy()
        new[3] = 1
        r = study.decision(old,new,old,new,2*np.sqrt(x),2*np.sqrt(y))
        self.assertEqual(r['first'],4)
        self.assertTrue(r['agree'])
        self.assertLess(r['risk'],.01)
        self.assertGreater(r['risk'],r['threshold'])
        self.assertAlmostEqual(r['at_first'],40*r['risk'])
        self.assertAlmostEqual(r['threshold'],2*(np.sqrt(.51)-np.sqrt(.49))**2/40)

    def test_tail_dominates_runner_and_bounds_every_decision(self):
        rng=np.random.default_rng(991)
        for _ in range(40):
            x=rng.dirichlet(np.ones(7),8)
            y=rng.dirichlet(np.ones(7),8)
            a=torch.from_numpy(x).log()
            ids,ref=memory.teacher(a,3)
            b=memory.phi(memory.buckets(torch.from_numpy(y).log(),ids))
            p,q=x.argmax(1).tolist(),y.argmax(1).tolist()
            d=study.decision(p,q,p,q,ref.numpy(),b.numpy())
            self.assertTrue(d['agree'])
            if p!=q:
                self.assertGreaterEqual(d['risk']+1.e-7,d['threshold'])
        a=np.array([[.4,.12,.10,.38]])
        d=study.decision([3],[3],[3],[3],2*np.sqrt(a),2*np.sqrt(a))
        self.assertAlmostEqual(d['threshold'],2*(np.sqrt(.4)-np.sqrt(.38))**2)
        self.assertEqual(d['first'],0)
        self.assertIsNone(d['at_first'])

    def test_backend_mismatch_and_no_false_margin_claim(self):
        v=np.array([[1.9,.6,.1],[1.8,.5,.2]])
        out=study.decision([1,2],[1,4],[1,1],[1,1],v,v)
        self.assertFalse(out['agree'])
        self.assertEqual(out['threshold'],0.)
        with self.assertRaises(ValueError):
            study.decision([1,2],[1],[1,2],[1,2],v,v)
        with self.assertRaises(ValueError):
            study.decision([1,2],[2],[1,2],[2,1],v,v)

    def test_counts_never_use_unseen_or_wrong_as_correct(self):
        record=dict(first=1,agree=True,threshold=.001,at_first=.06,risk=.003,
                    path_match=True,torch_unchanged=False)
        data = dict(train=[.04,.002],dev=[.02,.004,.03,.018],answers={'0':record,'2':record})
        before=dict(train=[.1,.0],dev=[.03,.0,.012,.008])
        stats=report.summarize(data,before,[1,0,1,0],[0,1,0,0])
        self.assertEqual((stats['lost'],stats['lost_below_limit'],stats['lost_output_low']),(2,1,2))
        self.assertEqual((stats['dev_excess'],stats['train_excess']),(2,0))
        self.assertEqual(stats['lost_peak_only'],2)
        self.assertEqual((stats['start_excess'],stats['lost_excess']),(1,1))
        self.assertEqual((stats['changed'],stats['torch_changed'],stats['all_agree']),(2,2,2))
        self.assertAlmostEqual(stats['start_risk'],.05)
        with self.assertRaises(ValueError):
            report.summarize(data,before,[0,1,1,0],[0,1,0,0])
        for field,value in [('path_match',False),('torch_unchanged',True)]:
            inconsistent=dict(data,answers={'0':dict(record,**{field:value}),'2':record})
            with self.assertRaises(ValueError):
                report.summarize(inconsistent,before,[1,0,1,0],[0,1,0,0])

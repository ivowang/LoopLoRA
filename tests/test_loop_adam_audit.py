import unittest
from experiments.loop_adam.audit import check_event, validate_finish, freeze_hash


class EventAudit(unittest.TestCase):
    def test_upload_receipt(self):
        from experiments.loop_adam.audit import cloud
        meta=dict(name='test',signature='s',id="looplora_aa",project="loora",records=2,
                  url="https://swanlab.cn/@test/loora/runs/looplora_aa")
        verified=dict(state="FINISHED",signature="s",run_id="looplora_aa",project="loora",
                      metrics=2,name='test',scalars=4)
        samples={"step-1":{"a":1,"b":2},"step-10":{"a":2,"b":1}}
        from experiments.loop_adam.audit import digest
        verified['series']=digest(samples)
        safe=cloud(meta,verified,"s","test",samples)
        self.assertNotIn("url",safe)
        self.assertEqual(safe["scalars"],4)
        with self.assertRaises(ValueError):
            cloud(meta,dict(verified,scalars=3),"s","test",samples)
        with self.assertRaises(ValueError):
            cloud(meta,dict(verified,series='other'),"s","test",samples)

    def test_actual_rotation_and_matching_reject(self):
        rec=dict(g=1601,stage=2,rows=17,batch='abc',tokens=45,micro=1,norm=1.,ce=.5,motion=1.,
                 radius=1.,gain=.7,accepted=True,reason='accepted',shift=.2,change=-1.2,dim=3,
                 norm_error=0.,gain_error=0.,proposed_change=-1.2,proposed_shift=.2,
                 proposed_norm_error=0.,proposed_gain_error=0.,split_error=1e-7,sum_error=.0001,
                 movable=.3,tangent=.2)
        def check(r):
            check_event(r,1601,'loop','abc',17,45)
        check(rec)
        for k,x in [('change',.02),('norm_error',.03),('motion',1.5),('shift',.8),('gain',0),
                    ('rows',13),('g',24),('tokens',42),('batch','zz'),('micro',2),('ce',float('nan'))]:
            with self.assertRaises(ValueError):
                check(dict(rec,**{k:x}))
        rejected=dict(rec,change=0.,shift=0.,reason='proxy',accepted=False,proposed_change=.1)
        check(rejected)
        with self.assertRaises(ValueError):
            check(dict(rec,norm_error=-1.,proposed_norm_error=-1.))
        with self.assertRaises(ValueError):
            check(dict(rejected,motion=.1))

    def test_finish(self):
        data=dict(g=16000,signature='sig',examples=256000,tokens=4616784,records='log')
        validate_finish(data,'sig','log',16000)
        for k in ('tokens','examples','signature','records','g'):
            with self.assertRaises(ValueError):
                validate_finish(dict(data,**{k:0}),'sig','log',16000)
        with self.assertRaises(ValueError):
            validate_finish(data,'sig','log',16001)

    def test_fixed_input(self):
        start=dict(projections={"q":{"rank":8,"input":"a2"},"v":{"rank":0,"input":"z"}},
                   parameters=8*2048)
        prior={"q":[["a","b"]],"v":[]}
        now={"q":[["a","b"],["a2","b2"]],"v":[]}
        freeze_hash(start,prior,now)
        for bad in (dict(now,v=[["z","v"]]),dict(now,q=[["a","b"],["new","b2"]]),
                    dict(now,q=[["a","new"],["a2","b2"]])):
            with self.assertRaises(ValueError):
                freeze_hash(start,prior,bad)

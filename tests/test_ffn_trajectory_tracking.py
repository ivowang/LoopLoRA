import unittest
from experiments.ffn_trajectory.tracking import probe_stream,train_stream


class Tracker(unittest.TestCase):
    def test_probe_swan_labels(self):
        tasks=[dict(position=1,base=1.,trials=[dict(arm='trajectory',rho=.01,ce=1.2,kl=.05,response=.007)]),
               dict(position=2,base=.8,trials=[dict(arm='trajectory',rho=.01,ce=.7,kl=.003,response=.02)])]
        stream=probe_stream([dict(stage=2,tasks=tasks,seconds=8.)])
        self.assertAlmostEqual(stream['step-2']['trajectory/p10000_new'],.1)
        self.assertAlmostEqual(stream['step-2']['trajectory/p10000_old'],.2)

    def test_train_log(self):
        data = [dict(step=i,tokens=14,scores={'final':dict(ce=1.2),'trajectory':dict(ce=.8)})
                for i in range(1,14)]
        rows=train_stream(data,13)
        self.assertEqual(list(rows),['step-1','step-10','step-13'])
        self.assertAlmostEqual(rows['step-10']['trajectory/ce'],.8)
        self.assertEqual(train_stream(data[:11],13)['step-10'],rows['step-10'])

    def test_resume_only_logs_unseen_values_and_validates_prior_steps(self):
        from experiments.ffn_trajectory.tracking import uploaded,remaining
        stream={'step-1':{'x':.2,'y':2},'step-10':{'x':.4,'y':3}}
        series=[dict(key='x',metrics=[dict(step=1,value=.20000001),dict(step=10,value=.4)]),
                dict(key='y',metrics=[dict(step=1,value=2.)])]
        seen=uploaded(stream,series)
        self.assertEqual(remaining(stream,seen),{'step-10':{'y':3}})
        self.assertFalse(remaining(stream,stream))
        with self.assertRaises(ValueError):
            uploaded(stream,series+series)
        series[0]['metrics'][0]['value']=1
        with self.assertRaises(ValueError):
            uploaded(stream,series)

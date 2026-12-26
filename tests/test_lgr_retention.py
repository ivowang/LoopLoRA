import unittest

import numpy as np

from test_lgr_metrics import fixture, set_pass
from experiments.lgr import metrics, retention


class TestOldAnswers(unittest.TestCase):
    def test_joint_exit_groups_partition_the_gap_including_the_last_task(self):
        x,y=np.zeros((10,10,4)),np.zeros((10,10,4))
        x[1,1]=[1,1,0,0]
        y[1,1]=[1,0,1,0]
        x[9,1]=[0,1,1,0]
        y[9,1]=[1,0,1,1]
        x[9,9]=[1,1,0,1]
        tasks=list('abcdefghij')
        rows=retention.joint_exit(x,y,tasks,'baseline')
        self.assertEqual(sum(r['n'] for r in rows),40)
        self.assertEqual(sum(r['gap'] for r in rows),2)
        second=[r for r in rows if r['task']=='b']
        self.assertEqual([(r['group'],r['n'],r['gap']) for r in second],
                         [('both',1,-1),('lgr_only',1,1),('other_only',1,0),('neither',1,-1)])
        self.assertEqual((rows[-1]['group'],rows[-1]['n'],rows[-1]['gap']),('last',4,3))
        with self.assertRaises(ValueError):
            retention.joint_exit(x,y[:,:,:1],tasks,'baseline')
        x[1,1,3]=np.nan
        with self.assertRaises(ValueError):
            retention.joint_exit(x,y,tasks,'baseline')

    def test_exits_use_only_earlier_tasks_and_count_recovered_answers_once(self):
        data = fixture('stream','loop')
        for k,row in ((1,[1,1,1,0]),(2,[0,1,0,1]),(3,[1,1,0,1]),(10,[1,0,0,1])):
            set_pass(data,k,1,row)
        set_pass(data,10,10,[1]*4)
        last = data['cells'][-10]
        last.update(tokens=[2,13,3,2],valid=[1,0,1,1],length=[0,1,0,0])
        x = metrics.validate([data],4)['stream-loop']
        rows = retention.decompose(data,x,'stream')
        self.assertEqual(len(rows),9)
        first=rows[0]
        self.assertEqual((first['start'],first['lost'],first['won']),(3,2,1))
        self.assertEqual((first['ever_lost'],first['back'],first['always']),(3,1,0))
        self.assertEqual((first['capped'],first['invalid_uncapped'],first['valid_uncapped']),(1,0,1))
        self.assertEqual(first['same_tokens'],0)

    def test_switch_uses_common_stage_eight_and_separates_format_from_cap(self):
        data = fixture('control','inflora')
        set_pass(data,1,1,[0]*4)
        set_pass(data,8,1,[1,1,0,0])
        set_pass(data,9,1,[0,0,0,1])
        set_pass(data,8,9,[1]*4)
        data['cells'][80].update(valid=[0,1,1,1])
        x=metrics.validate([data],4)['inflora']
        rows=retention.decompose(data,x,'fork')
        self.assertEqual(len(rows),8)
        first=rows[0]
        self.assertEqual((first['start'],first['lost'],first['won']),(2,2,1))
        self.assertEqual((first['back'],first['capped'],first['invalid_uncapped'],first['same_tokens']),(0,0,1,1))
        with self.assertRaises(ValueError):
            retention.decompose(data,x,'mixed')

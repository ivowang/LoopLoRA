import unittest

from test_lgr_metrics import fixture, set_pass
from experiments.lgr import metrics, retention


class TestOldAnswers(unittest.TestCase):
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

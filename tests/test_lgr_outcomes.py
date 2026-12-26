import unittest
from test_lgr_metrics import fixture, set_pass
from experiments.lgr import outcomes


class TestPairedResults(unittest.TestCase):
    def test_fork_only_sends_the_real_rows_and_control(self):
        a,b = fixture('fork','loop'),fixture('control','inflora')
        for z in (a,b):
            set_pass(z,8,1,[1,1,1,0])
        set_pass(b,9,1,[1,0,1,0])
        set_pass(a,9,9,[1,0,1,0])
        log=outcomes.columns('fork',[a,b],4)
        self.assertEqual(list(log),['step-12800','step-14400'])
        self.assertEqual(log['step-14400']['fork-loop/name8'],50)
        self.assertEqual(log['step-14400']['inflora/old8'],6.25)
        self.assertNotIn('training',str(log))
        self.assertNotIn('id',str(log))

    def test_full_has_no_mixed_diagonal(self):
        a,b = fixture('stream','tied'),fixture('control','mixed')
        set_pass(a,2,2,[1,1,1,1])
        set_pass(b,10,5,[1,1,1,1])
        log=outcomes.columns('stream',[a,b],4)
        self.assertEqual(len(log),10)
        self.assertNotIn('mixed/seen',log['step-3200'])
        self.assertEqual(log['step-3200']['stream-tied/seen'],50)
        self.assertEqual(log['step-16000']['mixed/seen'],10)
        self.assertEqual(log['step-16000']['stream-tied/instant'],10)
        with self.assertRaises(ValueError):
            outcomes.columns('fork',[a,b],4)

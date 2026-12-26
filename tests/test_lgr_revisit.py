import unittest
from experiments.lgr import revisit
from experiments.lgr.metrics import digest


def record(g,ids,risk,measured=None,scale=1.):
    return dict(g=g,stage=len(ids)+1,old_ids=ids,risk=risk,measured=measured,
                checks=measured is not None,scale=scale,motion=.03*scale)


class TestRevisit(unittest.TestCase):
    def test_first_revisit_only_and_intervening_updates_exclude_both_endpoints(self):
        log=[record(1,[3],[.003],[.005]),record(2,[2],[.09],[.09],0.),
             record(3,[7],[.8]),record(4,[3],[.015]),record(5,[2],[.009]),
             record(6,[3],[.006])]
        a,b=sorted(revisit.count(log,digest(log)),key=lambda r:r['zero'])
        self.assertEqual((a['reads'],a['pairs'],a['safe'],a['increase'],a['crossed']),(1,1,1,1,1))
        self.assertEqual((a['delay'],a['moves']),(2,1))
        self.assertEqual((b['safe'],b['recovered'],b['delay'],b['moves']),(0,1,2,2))
        with self.assertRaises(ValueError):
            revisit.count(log,'wrong')

    def test_equal_ids_across_tasks_or_anchors_do_not_join(self):
        log=[record(1,[3],[.01],[.01]),
             record(2,[3,3],[.005,.1],[.005,.08]),
             record(3,[3,3],[.0100003,.19],[.006,.11])]
        old,a,b=sorted(revisit.count(log,digest(log)),key=lambda r:(r['k'],r['old']))
        self.assertEqual((old['reads'],old['pairs']),(1,0))
        self.assertEqual((a['reads'],a['pairs'],a['delay'],a['crossed']),(2,1,0,0))
        self.assertEqual((b['reads'],b['pairs'],b['increase'],b['crossed']),(2,1,1,0))

    def test_excessive_checked_update_rejected(self):
        log=[record(1,[1],[.01],[.02])]
        with self.assertRaises(ValueError):
            revisit.count(log,digest(log))

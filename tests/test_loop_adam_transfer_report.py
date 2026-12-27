import copy
import unittest

from experiments.loop_adam.transfer import panel
from experiments.loop_adam.transfer_report import contributions, check_panels, weighted, counts


def make(offset):
    state=3200+offset
    ident=dict(stage=3,arm='lora-loop',offset=offset,step=state+1)
    panels=[]
    for i in range(1,4):
        ce=dict(adam=4.,loop=4.+i,raw_loop=4.+i,equal_chord=4.-i,global_free=3.)
        slopes={'loop':1. if i==1 else -3.,'global':2.}
        panels.append(dict(task=i,indices=panel(3,i,offset),ce=ce,grad_ce=4.,
                           entry_slopes=dict(loop=.25,**{'global':.2}) if i==3 else None,
                           slopes=slopes))
    rec=dict(panels=panels,actual=dict(accepted=True,reason='accepted',radius=1.),
             original=dict(accepted=True,chord=1.),matched=dict(accepted=False,chord=1.,reason='proxy'),
             current=dict(before=5.,adam=4.,loop=3.,raw_loop=3.,equal_chord=4.,global_free=5.),
             global_free=dict(accepted=True),geometry=dict(rho=1.,rho_all=1.2))
    return dict(identity=ident,result=rec)


class ReportTest(unittest.TestCase):
    def test_reject_repeats_and_skip(self):
        a=make(400)
        check_panels(a)
        for change in ('duplicate','missing','bad_match'):
            b=copy.deepcopy(a)
            if change=='duplicate':
                ids=b['result']['panels'][0]['indices']
                ids[1]=ids[0]
            elif change=='missing':
                b['result']['panels'].pop()
            else:
                b['result']['matched']['chord']=.8
            with self.assertRaises(ValueError):
                check_panels(b)

    def test_state_then_stage(self):
        a=make(400)
        row,panels=contributions(a,['a','b','c'])
        self.assertEqual(len(panels),3)
        self.assertEqual(row['loop_old'],-1.5)
        self.assertEqual(row['loop_new'],-3.)
        self.assertEqual(row['raw_pair_old'],-3.)
        self.assertEqual(row['global_free_new'],1.)
        self.assertEqual(row['loop_train'],1.)
        self.assertEqual(row['loop_old_slope'],-1.)
        self.assertEqual(row['loop_entry'],.25)
        self.assertEqual(row['loop_path'],-3.25)
        self.assertFalse(row['both_pass'])
        self.assertTrue(row['pairable'])
        b=dict(row,n=85,loop_old=1.,loop_new=-1.)
        c=dict(row,n=85,loop_old=1.,loop_new=1.)
        self.assertAlmostEqual(weighted([row,b,c],'loop_old'),41/256)
        self.assertEqual(counts([row,b,c],'loop'),[3,1,0,1,1,0])
        self.assertEqual(counts([dict(row,loop_new=0.),dict(row,loop_new=None)],'loop'),[1,0,0,0,0,1])
        self.assertIsNone(weighted([], 'loop_old'))

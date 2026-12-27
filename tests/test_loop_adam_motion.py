import unittest

import numpy as np

from experiments.loop_adam.motion import displacements, travel, response_percent


def block(*pairs):
    return {'layer':{'updates':list(pairs)}}


class MotionTest(unittest.TestCase):
    def test_use_previous_response_energy(self):
        data=dict(prior_energy=50.,history_energy=100.,exit_risk=5.)
        self.assertEqual(response_percent(data,True),10.)
        self.assertIsNone(response_percent({},False))
        with self.assertRaises(ValueError):
            response_percent(data,False)
        with self.assertRaises(ValueError):
            response_percent(dict(data,prior_energy=0),True)

    def test_effective_increment_and_factor_displacement(self):
        z=np.random.default_rng(21)
        a,b=z.normal(size=(2,5)),z.normal(size=(5,2))
        u,v=z.normal(size=a.shape),z.normal(size=b.shape)
        s,t=displacements(block((a,b)),block((u,v)),True)
        self.assertAlmostEqual(s,np.sqrt(np.sum((u-a)**2)+np.sum((v-b)**2)))
        self.assertAlmostEqual(t,np.linalg.norm(v@u-b@a))
        s,t=displacements(block((a,b)),block((a,b),(u,v)),False)
        self.assertAlmostEqual(s,np.linalg.norm(v))
        self.assertAlmostEqual(t,np.linalg.norm(v@u))
        with self.assertRaises(ValueError):
            displacements(block((a,b)),block((u,b),(u,v)),False)

    def test_cancellation_and_angle(self):
        rows=[dict(motion=1.,tokens=2,ce=4.,accepted=True,radius=1.,shift=np.sqrt(2)),
              dict(motion=1.,tokens=1,ce=1.,accepted=False)]
        same=travel(rows,2.)
        self.assertAlmostEqual(same['fraction'],100.)
        self.assertAlmostEqual(same['relative'],np.sqrt(2))
        self.assertAlmostEqual(same['angle'],90.)
        self.assertAlmostEqual(same['last_ce'],3.)
        self.assertEqual(travel(rows,0.)['relative'],0.)
        self.assertAlmostEqual(travel(rows,np.sqrt(2))['relative'],1.)
        with self.assertRaises(ValueError):
            travel(rows,2.5)

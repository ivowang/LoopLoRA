import unittest
import numpy as np
from experiments.loop_adam.figures import gains, retention_grid


class FiguresTest(unittest.TestCase):
    def test_contrast(self):
        p=np.zeros((10,10,2))
        q=p.copy()
        p[0,0,0]=1
        p[-1,1,0]=1
        q[3,3,0]=1
        p[-1,1,1]=1
        vals=gains(p,q)
        self.assertAlmostEqual(vals[0][0],0.)
        self.assertAlmostEqual(vals[1][0],10.)
        self.assertAlmostEqual(vals[2][0],10.)
        self.assertTrue(all(lo<=v<=hi for v,lo,hi in vals))

    def test_grid(self):
        x=np.zeros((10,10,4))
        x[2,2,1]=1
        x[4:,2,1]=1
        x[6:,1,2]=1
        z=retention_grid(x)
        self.assertTrue(np.isnan(z[1,1]))
        self.assertEqual(z[2,3],-1.)
        self.assertEqual(z[2,4],1.)
        self.assertEqual(z[1,6],1.)
        self.assertEqual(np.nansum(z),1.)
        with self.assertRaises(ValueError):
            retention_grid(x[:9])

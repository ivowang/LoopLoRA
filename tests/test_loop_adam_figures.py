import unittest
import numpy as np
from experiments.loop_adam.figures import gains, matrix_paths, motion_grid, retention_grid, seen_scores


class FiguresTest(unittest.TestCase):
    def test_matrix_plot_uses_nonidentity_denominator(self):
        cells=[]
        for k in (9,10):
            cell=dict(identity_target=[1,0,0],identity_output=[1,0,int(k==10)],
                      valid=[1,1,1],task='matrix',k=k)
            cell['pass']=[1,1,int(k==9)]
            cells.append(cell)
        paths=matrix_paths([{'arm':'lora-penalty','cells':cells}],('lora-penalty',),'matrix',9)
        self.assertEqual(paths[0],2)
        np.testing.assert_array_equal(paths[1],[[2,1]])
        np.testing.assert_array_equal(paths[2],[[0,1]])
        with self.assertRaises(ValueError):
            matrix_paths([{'arm':'lora-penalty','cells':cells}],('lora-penalty',),'matrix',8)

    def test_motion_pairs_each_switch_to_its_own_task(self):
        x=np.zeros((10,10,4),dtype=np.uint8)
        x[0,1,:3]=1
        x[1,1,:2]=1
        x[9,9,:2]=1
        rows=[dict(arm='lora-adam',stage=k,relative=.25*k,immediate=x[k-1,k-1].mean()*100)
              for k in range(2,11)]
        m,u=motion_grid({'lora-adam':x},rows[::-1])
        self.assertEqual(m.shape,(1,9))
        self.assertEqual((m[0,0],m[0,-1]),(.5,2.5))
        self.assertEqual((u[0,0],u[0,-1]),(-25.,50.))
        for bad in (rows[:-1],rows+[rows[0]],[rows[0] | dict(immediate=0)]+rows[1:],
                    [rows[0] | dict(relative=-1)]+rows[1:]):
            with self.assertRaises(ValueError):
                motion_grid({'lora-adam':x},bad)

    def test_trajectories_begin_at_exit(self):
        x=np.ones((10,10,4))
        x[3:,2,:3]=0
        s=seen_scores(x)
        self.assertTrue(np.isnan(s[2,:2]).all())
        self.assertEqual(s[2,2],100.)
        self.assertEqual(s[2,-1],25.)
        self.assertEqual(np.isfinite(s).sum(),55)
        with self.assertRaises(ValueError):
            seen_scores(x[:7])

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

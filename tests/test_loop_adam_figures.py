import unittest
import numpy as np
from experiments.loop_adam.figures import cumulative_grid, gains, matrix_paths, motion_grid, retention_grid, seen_scores


class FiguresTest(unittest.TestCase):
    def test_neighbor_cosines_use_the_previous_step_on_the_same_path(self):
        from experiments.loop_adam.figures import neighbor_cosines
        steps=[dict(g=15601,length=2.,adam=1.,prev=None,prev_adam=None),
               dict(g=15602,length=3.,adam=5.,prev=-3.,prev_adam=5.),
               dict(g=15603,length=4.,adam=2.,prev=9.,prev_adam=-8.)]
        measured,native=neighbor_cosines(steps)
        np.testing.assert_allclose(measured,[-.5,.75])
        np.testing.assert_allclose(native,[1.,-.8])
        for bad in [steps[::2],steps[:1],steps[:2]+[steps[2] | dict(prev=-13)]]:
            with self.assertRaises(ValueError):
                neighbor_cosines(bad)

    def test_source_curves_reproduce_the_pooled_values_and_keep_base_separate(self):
        from experiments.loop_adam.figures import response_curves
        rows=[dict(host='lora',stage='10',anchor=str(i) if i else '',source=s,
                   reduction=d+.01*i) for i in range(10)
              for s,d in [('loop',.05),('adam',-.03),('pooled',.01),('frozen',.15)]]
        lines,neutral=response_curves(rows[::-1],'lora')
        np.testing.assert_allclose(lines[0],[5.,-3.])
        np.testing.assert_allclose(lines[9],[14.,6.])
        self.assertAlmostEqual(neutral,15.)
        broken=[rows[0] | dict(reduction=1.)]+rows[1:]
        for invalid in (broken,rows[1:],rows+[rows[1]]):
            with self.assertRaises(ValueError):
                response_curves(invalid,'lora')

    def test_response_and_net_correct_count_use_the_same_task_and_exit(self):
        a=np.zeros((10,10,4),dtype=np.uint8)
        b=a.copy()
        a[0,0,:3]=1
        a[9,0,:1]=1
        b[0,0,:1]=1
        b[9,0,:1]=1
        names=[f't{i}' for i in range(10)]
        panels={'lora-adam':a,'lora-loop':b}
        rows=[dict(host='lora',stage=k,anchor=i,task=names[i-1],
                   adam_relative=.25,loop_relative=.27,drift_reduction=-.02,
                   retention_gain=50 if i==1 else 0) for k in range(2,11) for i in range(1,k)]
        drift,net=cumulative_grid(panels,rows[::-1],names,'lora')
        self.assertEqual(drift.shape,(9,9))
        self.assertEqual(np.isfinite(net).sum(),45)
        self.assertTrue(np.isnan(drift[1,0]))
        self.assertAlmostEqual(drift[0,-1],-2.)
        self.assertEqual(net[0,-1],2)
        self.assertEqual(net[-1,-1],0)
        variants=[rows[:-1],rows+rows[:1]]
        for patch in (dict(task='t2'),dict(drift_reduction=.02),dict(retention_gain=-50),
                      dict(loop_relative=float('nan')),dict(anchor=2)):
            variants.append([rows[0] | patch]+rows[1:])
        for broken in variants:
            with self.assertRaises(ValueError):
                cumulative_grid(panels,broken,names,'lora')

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

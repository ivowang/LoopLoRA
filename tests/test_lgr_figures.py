import unittest
import numpy as np
from experiments.lgr import figures


class TestPlottedData(unittest.TestCase):
    def test_memory_panels_use_matched_batches_and_keep_the_two_estimates_separate(self):
        fork,layout,stream=[],[],[]
        for i,arm in enumerate(('loop','tied','sample','replay','inflora')):
            left=arm if i==4 else 'fork-'+arm
            right=arm if i==4 else 'stream-'+arm
            for panel,n,avg in [('cached',256,.20),('other',12544,.23),('dev',2048,.34)]:
                fork.append(dict(method=left,panel=panel,n=n,mean1=avg))
            layout.append(dict(method=left,mean8=.20,mean12=.12+i*.01))
            for panel,n,avg in [('active',256,.02),('released',466,.91),('never',13678,.35),('dev',2304,.47)]:
                stream.append(dict(method=right,panel=panel,n=n,mean1=avg+i*.01))
        labels,data=figures.memory_data(fork[::-1],layout[::-1],stream)
        self.assertEqual(labels[0],'LGR')
        self.assertEqual(data.shape,(2,5,3))
        np.testing.assert_allclose(data[:,4],[[.16,.23,.34],[.06,.39,.51]])
        with self.assertRaises(ValueError):
            figures.memory_data(fork,[*layout,layout[1]],stream)
        with self.assertRaises(ValueError):
            figures.memory_data(fork,layout,stream[:-1])
        layout[2]['mean8']=.21
        with self.assertRaises(ValueError):
            figures.memory_data(fork,layout,stream)

    def test_per_task_and_mean_decomposition(self):
        a,b = np.zeros((10,10,4)),np.zeros((10,10,4))
        a[0,0,:]=1
        a[9,0,:2]=1
        b[1,1,:]=1
        a[9,9,:2]=1
        scores = figures.gaps(a,b)
        self.assertEqual(scores.shape,(11,3))
        np.testing.assert_allclose(scores[0],[100,-50,50])
        np.testing.assert_allclose(scores[1],[-100,100,0])
        np.testing.assert_allclose(scores[-2],[50,0,50])
        np.testing.assert_allclose(scores[-1],[5,5,10])
        with self.assertRaises(ValueError):
            figures.gaps(a,b*np.nan)

    def test_measured_after_exit_masks_the_diagonal_and_future(self):
        x = np.zeros((10,10,4))
        x[0,0,:]=1
        x[2,0,:1]=1
        x[0,1,:]=1
        changes = figures.after_exit(x)
        self.assertEqual(np.isfinite(changes).sum(),45)
        self.assertTrue(np.isnan(changes[0,1]))
        self.assertEqual(changes[2,0],-75)

    def test_constraints_and_old_item_counts_are_paired_by_name(self):
        records = [dict(task=str(i),old8='50',old9=str(50.-i*100/256),share='12.5') for i in range(8)]
        counts = [dict(method='fork-loop',task=str(i),lost=str(i+2),won='2') for i in reversed(range(8))]
        result = figures.pressure_data(records,counts)
        self.assertEqual(result[3],('3',50.,12.5,-3))
        complete=[dict(task=str(i),share=str((i+1)*100/36)) for i in reversed(range(8))]
        result = figures.pressure_data(records,counts,complete)
        self.assertEqual(result[3],('3',50.,12.5,400/36,-3))
        with self.assertRaises(ValueError):
            figures.pressure_data(records,counts,complete[:-1])
        with self.assertRaises(ValueError):
            figures.pressure_data(records,counts,[*complete,complete[-1]])
        counts[0]['lost']='50'
        with self.assertRaises(ValueError):
            figures.pressure_data(records,counts)

from copy import deepcopy
import unittest
from experiments.ffn_trajectory import cells as c


class Archive(unittest.TestCase):
    def test_recheck_fisher_panels_and_derived_metrics(self):
        for tag,n in c.SIZES.items():
            seen=0
            for k in c.a.stages(tag):
                for j in range(1,k+1):
                    ref=c.reference(tag)[k-1,j]
                    c.check_cell(tag,ref,j)
                    seen+=len(ref['values'])
                    self.assertLessEqual(c.first_stop(ref),1.)
            self.assertEqual(seen,n)

    def test_detect_bad_cluster_stop_and_item_grade(self):
        tag='ouro-crg'
        row=c.reference(tag)[1,1]
        for field,idx,value in [('cluster',0,21),('tokens',2,0),('tokens',5,row['cap']+1),
                                ('length',2,5),('values',1,21)]:
            changed=deepcopy(row)
            changed[field][idx]=value
            with self.assertRaises(ValueError):
                c.check_cell(tag,changed,1)
        with self.assertRaises(ValueError):
            c.check_cell(tag,dict(row,score=row['score']+.05),1)

    def test_incomplete_or_unpaired_row(self):
        group=dict(stage=2,cells={arm:[{'position':j} for j in (1,2)] for arm in c.MODES})
        c.shape(group,2)
        with self.assertRaises(ValueError):
            c.shape(group,3)
        group['cells']['entry'].reverse()
        with self.assertRaises(ValueError):
            c.shape(group,2)

    def test_reference_alignment_and_fisher_switches(self):
        from experiments.ffn_trajectory.results import reference
        report=reference()
        self.assertIn('| 切换平均 | 9.158 | 60.851 | +51.693 | -0.351 |',report)
        self.assertIn('| 切换平均 | 24.746 | 57.119 | +32.373 | -0.571 |',report)

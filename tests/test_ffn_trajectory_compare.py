import unittest

from experiments.ffn_trajectory import compare as c


def toy(k):
    def cell(j,values):
        return dict(position=j,values=values,cluster=[0,1],ids=f'ids{j}',task=str(j),prompts=str(j),
                    tokens=[2,3],length=[0,1],valid=[1,1])
    cells={}
    for arm in ('entry','final','trajectory','fisher'):
        cells[arm]=[]
        for j in range(1,k+1):
            vals=[10.,20.]
            if arm=='trajectory':
                if j==k:
                    vals=[20.,30.]
                elif j==1:
                    vals=[13.,11.] if k==2 else [4.,38.]
            cells[arm].append(cell(j,vals))
    return dict(stage=k,cells=cells)


class Contrasts(unittest.TestCase):
    def test_within_prompt_pairing_across_old_switches(self):
        # The weighted effect of task 1 cancels for each prompt, not only in expectation.
        rows=[toy(2),toy(3)]
        r=c.contrast(rows,'trajectory','final',draws=400)
        self.assertEqual(r['new']['mean'],10.)
        self.assertEqual(r['old']['mean'],0.)
        self.assertEqual((r['old']['lo'],r['old']['hi']),(0.,0.))
        self.assertEqual((r['old']['min_loo'],r['old']['max_loo']),(-3.,3.))
        self.assertAlmostEqual(r['seen']['mean'],((10.-3.)/2+(10.+6.)/3)/2)

    def test_exclude_cut_and_column(self):
        rows=[toy(2),toy(3),toy(4)]
        r=c.contrast(rows,'trajectory','entry',{2},draws=400)
        self.assertEqual(r['old']['mean'],4.5)
        self.assertEqual(r['old']['n'],2)
        detail=c.detail(rows,'trajectory',{2})
        self.assertEqual([row['stage'] for row in detail],[3,4])
        self.assertAlmostEqual(detail[0]['seen'],8.)
        self.assertAlmostEqual(detail[1]['seen'],16./3)

    def test_reject_unsynchronized_cluster(self):
        rows=[toy(2),toy(3)]
        rows[1]['cells']['trajectory'][0]['cluster']=[1,1]
        with self.assertRaises(ValueError):
            c.contrast(rows,'trajectory','final',draws=400)

    def test_distinguish_item_turnover_from_net_change(self):
        detail=c.detail([toy(2),toy(3)],'trajectory')
        self.assertEqual(detail[0]['lost'],4.5)
        self.assertEqual(detail[0]['regained'],1.5)
        self.assertEqual(detail[1]['lost'],1.5)
        self.assertEqual(detail[1]['regained'],4.5)
        self.assertEqual(detail[0]['old'],-3)
        self.assertEqual(detail[0]['first_old'],0.)

    def test_triangles_only_include_observed_values_and_stage_ids(self):
        from experiments.ffn_trajectory import results as r
        out='\n'.join(r.matrix([toy(2),toy(3)],'trajectory',['x','y','z']))
        self.assertIn('| 2 y | 12.00 | 25.00 | — |',out)
        self.assertIn('| 3 z | 21.00 | 15.00 | 25.00 |',out)

    def test_row_turnover_signed_and_gross(self):
        from experiments.ffn_trajectory import results as r
        def cell(vals):
            return dict(values=vals,valid=[1]*4,length=[0]*4,tokens=[4]*4,position=1,task='a')
        g=dict(stage=2,cells={'entry':[cell([0,100,0,100])],'final':[cell([100,0,100,100])]})
        record=r.turnover('t',g,'final',1)
        self.assertEqual(record['gain'],50.)
        self.assertEqual(record['loss'],25.)
        self.assertEqual(record['improved'],2)
        self.assertEqual(record['deteriorated'],1)
        self.assertEqual(record['score'],75.)
        self.assertEqual(record['delta'],25.)

    def test_old_conditioning_counts_cells_and_keeps_old_macro_denominator(self):
        from experiments.ffn_trajectory import retention
        rows=retention.old_panel([toy(2),toy(3)])
        self.assertEqual([(r['stage'],r['position']) for r in rows],[(2,1),(3,1),(3,2)])
        self.assertEqual([r['trajectory'] for r in rows],[-3.,6.,0.])
        self.assertEqual([r['diff'] for r in rows],[-3.,6.,0.])
        self.assertEqual([r['trajectory_loss'] for r in rows],[4.5,3.,0.])
        self.assertEqual(retention.counts(rows,'diff'),(1,1,1))

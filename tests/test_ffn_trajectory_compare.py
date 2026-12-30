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

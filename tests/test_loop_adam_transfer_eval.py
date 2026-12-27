import unittest
from experiments.loop_adam.transfer_eval import check_capture, summarize


class GenerationTests(unittest.TestCase):
    def test_layout_and_matched_alternatives(self):
        cells=[dict(name='adam',position=1,ids='u',prompts='v',projection='x',status=[0,1]),
               dict(name='adam',position=2,ids='w',prompts='z',projection='x',status=[1,0]),
               dict(name='loop',position=1,ids='u',prompts='v',projection='y',status=[1,1]),
               dict(name='loop',position=2,ids='w',prompts='z',projection='y',status=[0,0])]
        aliases=dict(adam='adam',loop='loop',global_free='adam',raw_loop='loop',equal_chord='adam')
        by=check_capture(cells,aliases,2,2)
        a=summarize(by['loop'],by['adam'])
        self.assertEqual(a['new'],-.5)
        self.assertEqual(a['old'],.5)
        self.assertEqual(a['old_won'],1)
        self.assertEqual(a['new_lost'],1)
        b=summarize(by['global_free'],by['adam'])
        self.assertEqual(b['new'],0.)
        for d in ({'projection':'stale'},{'ids':'u'},{'prompts':'v'},{'status':[0,1,0]},{'position':1}):
            with self.assertRaises(ValueError):
                check_capture([*cells[:-1],dict(cells[-1],**d)],aliases,2,2)
        with self.assertRaises(ValueError):
            check_capture(cells[:-1],aliases,2,2)
        with self.assertRaises(ValueError):
            check_capture(cells,dict(aliases,loop='adam'),2,2)

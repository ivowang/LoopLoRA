import unittest
from experiments.loop_adam.preflight import certified


class ProbeTest(unittest.TestCase):
    def test_probe_conditions(self):
        item=dict(mask_positions=526380,history_questions=1600,first_equal=True,
                  exact_resume=True,post_steps=4,max_norm_error=1e-7,max_gain_error=1e-6,
                  accepted=3,positive_changes=0)
        certified(item)
        for key,value in (('mask_positions',0),('first_equal',False),('exact_resume',False),
                          ('max_norm_error',.01),('max_gain_error',.01),('positive_changes',1)):
            with self.assertRaises(ValueError):
                certified(dict(item,**{key:value}))

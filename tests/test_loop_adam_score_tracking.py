import unittest

from experiments.loop_adam.score_tracking import score_series


class ScoreTrackingTests(unittest.TestCase):
    def test_prefix_is_a_score_across_seen_tasks(self):
        tasks=[f't{j}' for j in range(10)]
        counts=[[0]*10 for _ in range(10)]
        for i in range(10):
            counts[i][i]=128
        counts[0][-1]=256
        counts[2][0]=200
        data=score_series({'loop':counts},tasks)
        self.assertEqual(len(data),10)
        self.assertEqual(data['step-1600']['seen/loop'],50.)
        self.assertEqual(data['step-1600']['t9/loop'],100.)
        self.assertNotIn('forgetting/loop',data['step-1600'])
        self.assertAlmostEqual(data['step-4800']['forgetting/loop'],100*56/512)
        self.assertAlmostEqual(data['step-16000']['seen/loop'],5.)
        self.assertAlmostEqual(data['step-16000']['immediate/loop'],50.)
        self.assertAlmostEqual(data['step-16000']['forgetting/loop'],50.)
        self.assertEqual(sum(map(len,data.values())),129)

    def test_only_metrics_from_complete_panels(self):
        tasks=[f't{j}' for j in range(10)]
        for a in ([[0]*10]*9, [[257]*10]*10, [[0]*9]*10):
            with self.assertRaises(ValueError):
                score_series({'loop':a},tasks)
        with self.assertRaises(ValueError):
            score_series({'loop':[[0]*10]*10},tasks[:-1]+['t0'])

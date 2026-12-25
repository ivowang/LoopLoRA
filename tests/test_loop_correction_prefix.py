import unittest
from types import SimpleNamespace

from experiments.loop_correction.prefix import boundaries, validate_steps


class FirstTask(unittest.TestCase):
    def test_share_only_identical_first_task_batches(self):
        first = SimpleNamespace(batches=[[(0, 7)], [(1, 0)]], ends={1: 1, 2: 2})
        second = SimpleNamespace(batches=[[(0, 7)], [(0, 4)], [(1, 5)]], ends={2: 1, 3: 2})
        groups, cuts = boundaries({128: second, 64: first})
        self.assertEqual(cuts, {1: 64, 2: 128})
        self.assertEqual(groups, [[(0, 7)], [(0, 4)]])
        first.batches[0] = [(0, 6)]
        with self.assertRaises(ValueError):
            boundaries({128: second, 64: first})
        first.batches[0] = second.batches[0] = [(1, 0)]
        with self.assertRaises(ValueError):
            boundaries({128: second, 64: first})

    def test_validate_log(self):
        import hashlib
        batch = [[(0, 1), (0, 5)]]
        h = hashlib.sha256(b'[[0,1],[0,5]]').hexdigest()
        steps = [dict(g=1, rows=2, batch=h, tokens=9, ce=1.1, norm=0.4, micro=1)]
        self.assertEqual(validate_steps(steps, batch), (2, 9))
        for key, value in [('g', 2), ('tokens', 0), ('batch', 'wrong'), ('ce', float('nan'))]:
            with self.assertRaises(ValueError):
                validate_steps([dict(steps[0], **{key: value})], batch)

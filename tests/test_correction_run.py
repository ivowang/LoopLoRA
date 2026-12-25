import json
import tempfile
from pathlib import Path
import unittest
import torch

from experiments.loop_correction.train import audit_boundary, validate_probes, read_tip, write_tip
from experiments.loop_correction.check import check_replays


class TestRun(unittest.TestCase):
    def test_calls_forward_and_reverse(self):
        check_replays({'q': [1, 2, 3, 3, 2, 1], 'v': [1, 2, 3, 3, 2, 1]}, 3)
        for err in [[1, 2, 3, 3, 3, 3], [1, 2, 3], [1, 2, 3, 2, 1]]:
            with self.assertRaises(ValueError):
                check_replays({'q': err}, 3)

    def test_budget(self):
        import hashlib
        h = hashlib.sha256(b'[2,4]').hexdigest()
        ref = dict(cumulative_examples='5', target_tokens='11', step='3', task='abc',
                   indices_sha256=h, calibration_sha256=h)
        audit_boundary(3, 5, 11, 'abc', [[(1, 2), (1, 4)]], [2, 4], ref)
        for change in ({'task':'d'}, {'step':2}, {'target_tokens':12}, {'indices_sha256':'other'}):
            with self.assertRaises(ValueError):
                audit_boundary(3, 5, 11, 'abc', [[(1, 2), (1, 4)]], [2, 4], ref | change)

    def test_preflight(self):
        good = dict(gradient_relative=0., replay_exact=True, calls_ok=True, plain_equal=True,
                    direct_ce_error=0., nonzero_c_grad=True)
        validate_probes(good)
        for k in good:
            with self.assertRaises(ValueError):
                validate_probes(good | {k: False if isinstance(good[k], bool) else .1})

    def test_recreate_completion_only_with_verified_boundary(self):
        from experiments.loop_correction.train import seal, sha
        import hashlib
        group = [[(0, 1)]]
        steps = [dict(g=1, batch=hashlib.sha256(b'[[0,1]]').hexdigest(), tokens=3, rows=1,
                      micro=1, ce=1., norm=1., elapsed=1.)]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"stage-1.pt").write_bytes(b"blob")
            result = dict(g=1, weights=sha(d/"stage-1.pt"), signature='x')
            (d/"stage-1.json").write_text(json.dumps(result))
            seal(d, "x", steps, group, 1, 3, {1: 1})
            self.assertEqual(json.loads((d/"complete.json").read_text())["tokens"], 3)
            (d/"stage-1.pt").write_bytes(b"other")
            with self.assertRaises(ValueError):
                seal(d, "x", steps, group, 1, 3, {1: 1})

    def test_rewind_orphan_steps(self):
        from experiments.loop_correction.train import journal
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"events.jsonl").write_text('{"g":99}\n{')
            with journal(d, [{"g":1}, {"g":2, "stage":2}]) as f:
                f.write('{"g":3,"stage":2}\n')
            self.assertEqual([json.loads(s)["g"] for s in (d/"events.jsonl").read_text().splitlines()], [2, 3])

    def test_conflict_tip_is_weights_only(self):
        from looplora.correction import History
        h = History(.1)
        x, c = torch.zeros(2), torch.zeros(1, 2, 1)
        h.append(torch.eye(2), torch.tensor([[[[0.], [1.]]], [[[1.], [2.]]]]), x, c)
        _, _, info = h.apply(x, x-.1, c, torch.ones(2), torch.ones_like(c))
        self.assertGreater(info["conflicts"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_tip(d, "active", 6, {"steps": [info]})
            self.assertEqual(read_tip(d, "active")["steps"], [info])

    def test_tip_checksum_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.assertIsNone(read_tip(d, "a"))
            for end in (3, 4, 5):
                write_tip(d, "a", end, {"x": torch.arange(end)})
                payload = read_tip(d, "a")
                self.assertEqual(payload['g'], end)
                self.assertTrue(torch.equal(payload['x'], torch.arange(end)))
            with self.assertRaises(ValueError):
                read_tip(d, "b")
            ptr = json.loads((d / 'tip.json').read_text())
            with open(d / ptr['file'], 'ab') as fp:
                fp.write(b"X")
            with self.assertRaises(ValueError):
                read_tip(d, "a")

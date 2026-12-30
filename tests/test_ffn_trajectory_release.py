import unittest
from pathlib import Path
import tempfile
from experiments.ffn_trajectory import release as r


class Release(unittest.TestCase):
    def test_one_private_receipt_per_role(self):
        tags=r.names()
        self.assertEqual(len(tags),24)
        self.assertIn('ffn-trajectory-ouro-trace-train-k8',tags)
        self.assertNotIn('ffn-trajectory-ouro-trace-train-k1',tags)
        self.assertIn('ffn-trajectory-ouro-crg-probe',tags)

    def test_check_generation_and_reject_stale_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            dst=root/'report'
            src=root/'new'
            dst.mkdir()
            src.mkdir()
            for p in [dst,src]:
                (p/'a.md').write_text('d')
                (p/'a.csv').write_text('d')
                (p/'a.png').write_bytes(b'xyz')
            r.same(dst,src)
            (dst/'a.md').write_text('stale')
            with self.assertRaises(ValueError):
                r.same(dst,src)
            (dst/'a.md').write_text('d')
            (src/'a.csv').unlink()
            with self.assertRaises(ValueError):
                r.same(dst,src)

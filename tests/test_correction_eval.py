from types import SimpleNamespace
import tempfile
from pathlib import Path
import json
import unittest

from experiments.loop_correction.evaluate import select, complete, verify_file, store_file
from experiments.long_training_retention.catalog import digest


class Eval(unittest.TestCase):
    def test_regenerate_prompts_and_text(self):
        from experiments.loop_correction.evaluate import check_vllm
        tok = SimpleNamespace(bos_token_id=4, eos_token_id=0, encode=lambda s, **k: [1],
                              decode=lambda ids, **k: str(ids[0]))
        dev = [dict(id='q1', prompt="q")]
        meta = dict(caps=2, calls=2, source=dict(cap=2), prompts=digest([[4, 1]]))
        row = dict(generated_tokens=2, token_ids=[2,0], finish_reason='stop', prediction='2')
        check_vllm(meta, [row], dev, tok)
        check_vllm(meta, [dict(row, finish_reason='length', token_ids=[2,3])], dev, tok)
        for delta in [dict(token_ids=[0,0]), dict(prediction='3'), dict(token_ids=[2,3]),
                      dict(generated_tokens=1), dict(finish_reason='length')]:
            with self.assertRaises(ValueError):
                check_vllm(meta, [row | delta], dev, tok)
        with self.assertRaises(ValueError):
            check_vllm(meta | dict(prompts='x'), [row], dev, tok)

    def test_cells(self):
        self.assertEqual(select(4, 'ours', ['readouts', 'entry'], (3, 4)),
                         [(3, 3), (3, 4), (4, 1), (4, 2), (4, 3), (4, 4)])
        self.assertEqual(select(4, 'mixed', ['matrix'], None), [(4, i) for i in range(1, 5)])
        self.assertEqual(select(4, 'base', ['entry'], None), [(0, 1)])
        self.assertEqual(select(4, 'ours', ['readouts', 'matrix'], None),
                         [(i,j) for i in range(1,5) for j in range(1,5)])
        self.assertEqual(select(4, 'ours', ['study'], (1, 2)),
                         [(i,j) for i in range(1,3) for j in range(1,5)])
        self.assertEqual(select(4, 'base', ['study'], None), [(0, 1)])
        self.assertEqual(select(4, 'inflora', ['study'], None),
                         select(4, 'inflora', ['readouts','entry'], None))
        self.assertEqual(select(4, 'mixed', ['study'], None),
                         select(4, 'mixed', ['final'], None))

    def test_stale_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dev = [dict(id="q1", prompt="1+1?", target="2")]
            src = dict(task="NumGLUE-cm", checkpoint="a", engine="vllm")
            items = [dict(id="q1", prediction="2", generated_tokens=2, token_ids=[2,0], finish_reason='stop')]
            store_file(folder, src, dev, items, dict(projection_sha256="w", elapsed=.1))
            meta, out = verify_file(folder, src, dev)
            self.assertEqual(out, items)
            self.assertEqual(meta["score"], 1.)
            with self.assertRaises(ValueError):
                verify_file(folder, src | {"checkpoint":"b"}, dev)
            path = folder/"NumGLUE-cm.json"
            path.write_text(json.dumps(meta | dict(score=.99)))
            with self.assertRaises(ValueError):
                verify_file(folder, src, dev)

    def test_greedy(self):
        d = [dict(id="x", prompt="foo"), dict(id="y", prompt="bar")]
        rows = complete(d, [
            SimpleNamespace(token_ids=[1, 3, 0], finish_reason="stop"),
            SimpleNamespace(token_ids=[2], finish_reason="length")],
            SimpleNamespace(decode=lambda v, **kwargs: str(v[0])))
        self.assertEqual([r["id"] for r in rows], ["x", "y"])
        self.assertEqual(rows[0]["generated_tokens"], 3)
        self.assertEqual(rows[0]["prediction"], "1")
        with self.assertRaises(ValueError):
            complete(d, [], None)

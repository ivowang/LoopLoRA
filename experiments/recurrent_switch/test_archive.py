import hashlib
import os
from pathlib import Path
import unittest

import torch

from . import BUDGETS, TASKS, archive, examples, intervention
from .test_intervention import Trace


SOURCE = Path(os.environ.get("WORK", Path.home() / "looplm-scaling")) / "source"


class ArchiveTests(unittest.TestCase):
    def test_stage_is_read_from_the_serial_output_map(self):
        mapping = {str(100 * k): [16000, k] for k in range(1, 11)}
        self.assertEqual(archive.steps(mapping, 16000, "isomorphic_strings"), (800, 900))
        self.assertEqual(archive.steps(mapping, 16000, "binary_matrix"), (300, 400))
        mapping["900"][1] = 8
        with self.assertRaisesRegex(ValueError, "output"):
            archive.steps(mapping, 16000, "isomorphic_strings")

    def test_materialize_only_changes_the_resident_copy_and_checks_sha(self):
        backend = Trace()
        bare = intervention.modules(backend)
        state, key = {}, hashlib.sha256()
        for t, orig in zip(backend.targets(), bare, strict=True):
            orig.to(torch.bfloat16)
            orig.weight.zero_()
            pair = dict(a=torch.ones((8, 2)), b=torch.ones((2, 8)) / 8)
            state[t.name] = {"all": {"branches": [pair]}}
            key.update(t.name.encode())
            key.update(torch.ones_like(orig.weight).view(torch.uint8).numpy().tobytes())
        merged = archive.materialized(backend, state, key.hexdigest())
        for old, new in zip(bare, merged, strict=True):
            self.assertTrue((old.weight == 0).all() and (new.weight == 1).all())
            self.assertFalse(new.weight.requires_grad)
            self.assertNotEqual(old.weight.data_ptr(), new.weight.data_ptr())
        with self.assertRaisesRegex(ValueError, "projection"):
            archive.materialized(backend, state, "wrong")
        self.assertEqual(intervention.modules(backend), bare)

    @unittest.skipUnless((SOURCE / "series/transfer.sha256").is_file(), "local handoff unavailable")
    def test_authenticated_inputs_cover_all_twelve_pairs_and_restore_exact_id_order(self):
        by_stage = {}
        for task, (position, k) in TASKS.items():
            rows, ids = examples.dev(SOURCE, task)
            self.assertEqual(len(rows), 256)
            for budget in BUDGETS:
                pair = archive.checkpoints(SOURCE, budget, task, ids)
                self.assertEqual([item["k"] for item in pair], [k, k + 1])
                for item in pair:
                    self.assertEqual(item["step"], item["k"] * budget // 160)
                    self.assertGreaterEqual(item["k"], position)
                    self.assertEqual(by_stage.setdefault((budget, item["k"]), item["projection"]),
                                     item["projection"])
        self.assertEqual(len(by_stage), 15)
        with self.assertRaisesRegex(ValueError, "source"):
            archive.checkpoints(SOURCE, 16000, "binary_matrix", "changed")

    @unittest.skipUnless(os.environ.get("SWITCH_AUDIT_WEIGHTS") == "1", "optional CPU projection audit")
    def test_independent_cpu_reconstruction_of_all_fifteen_projections(self):
        from safetensors import safe_open
        from experiments.motivation_handoff.projections import merged, targets

        audited = {}
        with safe_open(SOURCE / "ouro/model.safetensors", framework="pt", device="cpu") as raw:
            for task in TASKS:
                _, ids = examples.dev(SOURCE, task)
                for budget in BUDGETS:
                    for item in archive.checkpoints(SOURCE, budget, task, ids):
                        key = (budget, item["k"])
                        if key not in audited:
                            factors = archive.weights(SOURCE, budget, item)
                            h = hashlib.sha256()
                            for name, weight in targets("ouro"):
                                value = merged(raw.get_tensor(weight), factors[name], "plain", 1)
                                h.update(name.encode())
                                h.update(value.contiguous().view(torch.uint8).numpy().tobytes())
                            audited[key] = h.hexdigest()
                        self.assertEqual(audited[key], item["projection"], key)
        self.assertEqual(len(audited), 15)


if __name__ == "__main__":
    unittest.main()

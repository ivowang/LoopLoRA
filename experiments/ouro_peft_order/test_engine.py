"""CPU regression tests for the frozen schedules, loss, penalty and adapter loading."""

from collections import Counter
import random
from unittest import TestCase
from unittest.mock import patch

import torch

from looplora.backends import load_backend
from looplora.shared_fisher import calibrate_shared
from looplora.training import (
    AdapterBank, METHODS, _autocast, batch_groups, encode_pair, pack_examples, train_stage,
)
from . import evaluate, train
from .protocol import (
    ARMS, BATCH, CAL_BATCH, DEPTH, LAMBDA, LR, PASSES, RANK, SEED, SKETCH, TASKS, WIDTH,
    jobs, method, plans, stride,
)
from .replay import merge


class Plans(TestCase):
    def test_grid_and_coverage(self):
        self.assertEqual(set(ARMS), {"s1", "m1", "o1", "s3", "m3", "o3"})
        cells = [(a, g, t) for a, g, names in jobs() for t in names]
        self.assertEqual(len(set(cells)), len(cells))
        self.assertEqual(len(cells), 688)
        for arm, (batches, times) in plans().items():
            local = Counter()
            n = stride(arm)
            for g, batch in enumerate(batches, 1):
                local[batch.task] += 1
                if g % n == 0:
                    self.assertEqual(set(times[g]), set(TASKS))
                if local[batch.task] % 100 == 0:
                    self.assertIn(batch.task, times[g])
            self.assertEqual(dict(local), dict.fromkeys(TASKS, n))
            self.assertEqual(len(times), dict(s1=10, o1=10, m1=19, s3=30, o3=30, m3=39)[arm])

    def test_common_batches(self):
        for k in "som":
            a, b = (plans()[k+e][0] for e in "13")
            self.assertEqual(a, tuple(x for x in b if x.local <= 100))
            first = next(i for i in range(len(a)) if a[i] != b[i])
            self.assertEqual(first, 965 if k == "m" else 100)
        a = plans()["m1"][0]
        self.assertEqual(Counter(x.task for x in a[900:]), dict.fromkeys(TASKS, 10))


def toy():
    return load_backend("toy", "cpu", dtype=torch.float32)


def examples(backend, i):
    return [encode_pair(backend.tokenizer, {"prompt": f"{i}+{j}=", "target": str(i+j)}, 64)
            for j in range(48)]


class Engine(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def compare(self, arm, stages):
        ref, actual = [AdapterBank(toy(), METHODS[method(arm)], DEPTH, 2.) for _ in range(2)]
        for stage in range(1, stages+1):
            seed = SEED * 1009 + stage
            for bank in (ref, actual):
                torch.manual_seed(seed)
                bank.start_task(RANK)
            ex = examples(ref.backend, stage)
            original = train_stage(ref, ex, device="cpu", depth=DEPTH, seed=seed,
                                   micro_batch=BATCH, effective_batch=BATCH, epochs=2,
                                   learning_rate=LR, strength=LAMBDA, stage=stage,
                                   microbatch_tokens=8192)
            actual.backend.model.train()
            params = [p for p in actual.backend.model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0., fused=False)
            rng = random.Random(seed)
            penalties = []
            # Only redirect device selection. The actual loss and optimizer path
            # is the same function that receives the precomputed CRG batches.
            with patch.object(train, "pack_examples", lambda group, pad, _: pack_examples(group, pad, "cpu")), \
                    patch.object(train, "_autocast", lambda bank, _: _autocast(bank, "cpu")):
                for _ in range(2):
                    for group in batch_groups(ex, BATCH, rng):
                        count = sum(len(x.target_ids) for x in group)
                        m = train.update(actual, group, count, params, optimizer, stage)
                        penalties.append(m["penalty"])
            self.assertEqual(sum(penalties)/len(penalties), original["mean_weighted_regularizer"])
            if stage > 1:
                self.assertGreater(max(penalties), 0)
            for left, right in zip(ref.parts(), actual.parts(), strict=True):
                for p, q in zip(left.parameters(), right.parameters(), strict=True):
                    self.assertTrue(torch.equal(p, q))
            for bank in (ref, actual):
                bank.finish_task()
                if bank.requires_calibration():
                    calibrate_shared(bank, ex[:8], device="cpu", depth=DEPTH, seed=seed+7,
                                     micro_batch=CAL_BATCH, width=WIDTH, sketch_rank=SKETCH,
                                     readout_depths=PASSES)
        return train.factors(actual)

    def test_ordinary_lora(self):
        self.compare("s1", 1)

    def test_shared_fisher_and_fold(self):
        state = self.compare("o3", 2)
        decoded, reference = toy(), toy()
        original = {k: v.clone() for k, v in decoded.model.state_dict().items()}
        merge(reference, state, 2)
        with patch.object(evaluate, "checkpoint", return_value=("test", state)):
            with evaluate.adapted(decoded, "o3", 600):
                for t, r in zip(decoded.targets(), reference.targets(), strict=True):
                    candidate = getattr(t.parent, t.attribute)._merged_base
                    self.assertTrue(torch.equal(candidate, getattr(r.parent, r.attribute).weight))
        for k, v in decoded.model.state_dict().items():
            self.assertTrue(torch.equal(original[k], v))

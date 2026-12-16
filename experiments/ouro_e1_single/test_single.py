"""Regression checks for schedule filtering, aligned rows and matched counts (CPU only)."""

from copy import deepcopy
import unittest

from experiments.ouro_crg_full_sft.common import ACTIVE, GATES
from experiments.ouro_e1_order import protocol as e1
from .audit import check_update
from .protocol import ARMS, END, TASKS, jobs, load_plan
from .tables import batch_table, build, compare_pairs


class OnePass(unittest.TestCase):
    def test_every_row_once(self):
        plans, points = load_plan()
        original, _ = e1.load_plan()
        for a, n in zip(ARMS, (100, 965)):
            self.assertEqual(tuple(original[a][:n]), plans[a][:n])
            self.assertNotEqual(original[a][n], plans[a][n])
            self.assertEqual(len(plans[a]), 1000)
            for task in TASKS:
                self.assertEqual(sorted(i for b in plans[a] if b.task == task for i in b.indices),
                                 list(range(1600)))
        self.assertCountEqual(plans["seq"], plans["mix"])
        self.assertEqual([g for g, ts in points["mix"].items() if len(ts) == 1],
                         [951, 971, 976, 982, 983, 984, 990, 995, 999])
        self.assertEqual(sum(len(ts) for _, _, ts in jobs(points)), 219)

    def test_single_pass_csv(self):
        rows = batch_table()
        self.assertEqual(len(rows), 1000)
        for arm in ARMS:
            ordered = sorted(rows, key=lambda r: r[arm+"_step"])
            self.assertEqual([r[arm+"_step"] for r in ordered], list(range(1, 1001)))
            for r, b in zip(ordered, load_plan()[0][arm], strict=True):
                self.assertEqual(r["batch_sha256"], b.identity)
                self.assertEqual((r["task"], r["task_step"]), (b.task, b.local))
                self.assertEqual(tuple(r[f"train_index_{i:02}"] for i in range(1, 17)), b.indices)

    def test_peft_alignment(self):
        from experiments.ouro_peft_order.protocol import plans
        sft, points = load_plan()
        for arm, peft in zip(ARMS, ("s1", "m1")):
            batches, obs = plans()[peft]
            self.assertEqual(batches, sft[arm])
            self.assertEqual(obs, {g: tuple(ts) for g, ts in points[arm].items() if g})

    def test_update_integrity(self):
        b = load_plan()[0]["seq"][100]
        record = dict(task=b.task, local=1, step=101, batch_sha256=b.identity,
                      tokens=b.tokens, padded=b.padded, loss=.5, grad_norm=1., seconds=.1,
                      gradient_tensors=267, nonzero_gradients=267, gradient_parameters=ACTIVE,
                      global_grad_after_clip=.99, inactive=sorted(GATES))
        check_update(record, 101, b)
        for k, v in (("task", "other"), ("local", 2), ("grad_norm", float("nan")),
                     ("loss", float("inf")), ("padded", 0), ("batch_sha256", "wrong"),
                     ("gradient_parameters", 0), ("nonzero_gradients", 266)):
            with self.assertRaises(ValueError, msg=k):
                check_update(dict(record, **{k: v}), 101, b)

    def test_match_by_id_and_direction(self):
        before = [dict(id=i, correct=i < 2) for i in range(5)]
        after = [dict(id=i, correct=i > 0 and i < 4) for i in range(5)]
        self.assertEqual(compare_pairs(before, after), dict(both=1, only_left=1,
                                                          only_right=2, neither=1))
        with self.assertRaises(ValueError):
            compare_pairs(before, after[::-1])
        with self.assertRaises(ValueError):
            compare_pairs(before, after[:-1])

    def test_true_completion_and_shared_base(self):
        # All grid observations after step 100 have the same local count for
        # the first sequential task. Only the precise step-100 row is A.
        scores, raw = {}, {}
        empty = [dict(id=i, correct=False) for i in range(256)]
        for a, g, tasks in jobs(load_plan()[1]):
            for t in tasks:
                correct = {("seq", 100, TASKS[0]): 12, ("seq", END, TASKS[0]): 3,
                           ("mix", 984, TASKS[0]): 4, ("mix", END, TASKS[0]): 8}.get((a, g, t), 0)
                scores[a, g, t] = dict(count=256, correct=correct, format_valid=256,
                                       length_stops=0, generated_tokens=256, sha256="")
                raw[a, g, t] = deepcopy(empty) if correct else empty
                for r in raw[a, g, t][:correct]:
                    r["correct"] = True
        out = build(scores, raw)
        row, mean = out.tasks[0], out.tasks[-1]
        self.assertEqual((row["seq_last_step"], row["seq_remaining"]), (100, 900))
        self.assertEqual((row["mix_last_step"], row["mix_remaining"]), (984, 16))
        self.assertEqual(tuple(mean[k] for k in ("seq_a", "mix_a", "seq_f", "mix_f")),
                         (12, 4, 3, 8))
        self.assertEqual(mean["f_gap_pp"], mean["a_gap_pp"]+mean["change_gap_pp"])
        self.assertEqual((out.pairs[-4]["only_left"], out.pairs[-3]["only_right"]), (9, 4))
        self.assertEqual(len(out.observations), 229)
        self.assertEqual(sum(o["task_complete_here"] for o in out.observations), 20)
        self.assertEqual(out.grid[0]["seq_correct"], out.grid[0]["mix_correct"])
        self.assertEqual(out.grid[-1]["seq_target_tokens"], out.grid[-1]["mix_target_tokens"])


if __name__ == "__main__":
    unittest.main()

"""CPU-only invariants for the exact grid, sampling, and raw-record checks."""

from collections import Counter
from random import Random
from unittest import TestCase
from unittest.mock import patch

from . import protocol as p
from .events import replay_progress, timeline
from .prefix import FACTORS, initial_sources


class Protocol(TestCase):
    def test_all_checkpoints(self):
        self.assertEqual(len(p.ARMS), 11)
        self.assertEqual(len(p.GRID), 10)
        self.assertEqual(sum(len(p.plan(a)) for a in p.ARMS), 95930)
        self.assertEqual(sum(sum(map(len, p.plan(a))) for a in p.ARMS), 1535000)
        self.assertEqual(sum(len(p.marks(a)) for a in p.ARMS), 167)
        self.assertEqual(len(list(p.jobs())), 20)
        for i, budget in enumerate(p.GRID):
            self.assertEqual(budget, 1000*2**i)
            g, serial = p.STEPS[budget], p.CL[budget]
            self.assertIn(g, p.marks(p.MIX))
            self.assertEqual(set(p.marks(serial)), set(range(g//10, g+1, g//10)))
            self.assertEqual([a for a, b, s in p.jobs() if b == budget and s == g], [p.MIX, serial])
            a, b = p.plan(p.MIX)[:g], p.plan(serial)
            self.assertEqual(Counter(map(len, a)), Counter(map(len, b)))
            self.assertEqual(sum(map(len, a)), budget)
        self.assertEqual(len(p.validate()), 10)

    def test_independent_streams(self):
        mixed = {t: [] for t in p.TASKS}
        for batch in p.plan(p.MIX):
            self.assertEqual(set(t for t, _ in batch), set(p.TASKS))
            for name, i in batch:
                mixed[name].append(i)
        for stage, t in enumerate(p.TASKS, 1):
            rng = Random(101*1009+stage)
            ids = []
            for _ in range(32):
                rows = list(range(1600))
                rng.shuffle(rows)
                ids.extend(rows)
            self.assertEqual(mixed[t], ids)
            for budget, arm in p.CL.items():
                n = budget//10
                stride = p.STEPS[budget]//10
                rows = [pair for batch in p.plan(arm)[(stage-1)*stride:stage*stride] for pair in batch]
                self.assertEqual(rows, [(t, i) for i in ids[:n]])
                self.assertEqual(list(p.calibration(arm, t)), ids[:min(128, n)])

    def test_rejects_single_task_batch(self):
        original = p.plan
        bad = (p.plan(p.CL[1000])[0], *p.plan(p.MIX)[1:])
        with patch.object(p, "plan", lambda a: bad if a == p.MIX else original(a)):
            with self.assertRaisesRegex(ValueError, "mixed batch"):
                p.validate()

    def test_rejects_unseen_calibration(self):
        original = p.calibration
        def future(arm, task):
            if arm == p.CL[1000]:
                return p.streams()[task][1:101]
            return original(arm, task)
        with patch.object(p, "calibration", future):
            with self.assertRaisesRegex(ValueError, "Calibration outside"):
                p.validate()

    def test_resume_requires_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "Resume gap"):
            timeline([dict(event="loading", start=60, arm="mixed", total=32000)], "mixed")

    def test_mixed_handoff(self):
        def record(name, **extras):
            return dict(arm=p.MIX, event=name, **extras)
        early = [record("loading", start=0, total=8000), record("snapshot", step=8000),
                 record("complete", steps=8000, sha256=FACTORS)]
        late = [record("loading", start=8000, total=32000), record("complete", steps=32000)]
        trace, starts, discarded = timeline(early, p.MIX, late)
        self.assertEqual(starts, [1, 8001])
        self.assertEqual(trace, [early[1], late[1]])
        self.assertEqual(discarded, [])
        for start in (0, 7500, 7999, 8001, 8500):
            with self.assertRaisesRegex(ValueError, "verified checkpoint"):
                timeline(early, p.MIX, [dict(late[0], start=start), late[1]])
        with self.assertRaisesRegex(ValueError, "verified checkpoint"):
            timeline(early[:-1]+[dict(early[-1], sha256="0"*64)], p.MIX, late)

    def test_initial_sources_are_scoped(self):
        inputs = {f"experiments/{part}/train.py": "new"
                  for part in ("ouro_peft_order", "ouro_peft_scaling")}
        result = initial_sources(inputs)
        self.assertEqual(result["experiments/ouro_peft_order/train.py"], "new")
        self.assertNotEqual(result["experiments/ouro_peft_scaling/train.py"], "new")
        self.assertEqual(set(inputs.values()), {"new"})

    def test_replay_must_match_both_diagnostics_and_physical_state(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.ouro_crg_full_sft.common import sha, write
        from . import audit

        rows = [dict(step=g, batch=p.digest(g), ce=1.2, grad_norm=0.4, penalty=0.)
                for g in range(7501, 8001)]
        anchor = dict(through_step=8000, factors=FACTORS)
        state = dict(optimizer="3"*64, rng=["4"*64, "5"*64])
        physical = {p.MIX: dict(continuity=state)}
        data = dict(first=7501, last=8000, metrics=p.digest(rows), environment={},
                    source_resume="1"*64, branches=["2"*64], anchor=anchor,
                    code=sha(p.HERE/"continuity.py"), **state)
        with TemporaryDirectory() as folder, patch.object(audit, "code_check"), \
                patch.object(audit, "check_initial", return_value=anchor):
            root = Path(folder)
            path = root/"continuity.json"
            write(root/"train"/p.MIX/"7500.json", dict(resume=data["source_resume"]))
            write(root/"train"/p.MIX/"8000.json", dict(branches=data["branches"], updates=rows))
            self.assertEqual(audit.check_continuity(root, {}, {}, True), anchor)
            write(path, data)
            result = audit.check_continuity(root, {}, physical, False)
            self.assertEqual(result["verified_updates"], 500)
            for change in (dict(metrics=p.digest(rows[1:])), dict(source_resume="6"*64),
                           dict(last=7999), dict(branches=["0"*64]), dict(optimizer="7"*64),
                           dict(rng=state["rng"][::-1])):
                with self.subTest(change=change):
                    write(path, dict(data, **change))
                    with self.assertRaisesRegex(ValueError, "replay mismatch|moments or RNG"):
                        audit.check_continuity(root, {}, physical, False)

    def test_initial_signature_excludes_later_batches(self):
        version = dict(config=dict(grid=list(p.INITIAL_GRID)))
        expected = p.digest([version, p.MIX, p.plan(p.MIX)[:8000]])
        self.assertEqual(p.signature(p.MIX, version), expected)
        with self.assertRaisesRegex(ValueError, "Unknown original arm"):
            p.signature("cl512", version)

    def test_extension_queue_does_not_reopen_initial_logs(self):
        from . import replicate
        from pathlib import Path
        with patch.object(replicate, "launch") as submit:
            for gpu, arms in replicate.EXTENSION.items():
                replicate.train_queue(gpu, arms, Path("/tmp"), extended=True)
            self.assertEqual([c.args[0] for c in submit.call_args_list], [
                {4: ("continued", replicate.MOD+".train", "mixed")},
                {5: ("cl512", replicate.MOD+".stable", "cl512")},
                {6: ("cl256", replicate.MOD+".stable", "cl256")},
            ])

    def test_rejects_reused_sample_with_identical_batch_length(self):
        original = p.plan
        selected = p.CL[1000]
        head, *rest = original(selected)
        altered = ((head[1], *head[1:]), *rest)
        with patch.object(p, "plan", lambda a: altered if a == selected else original(a)):
            with self.assertRaisesRegex(ValueError, "Unequal data"):
                p.validate()

    def test_event_failures_must_be_accounted_for(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .events import log_rows

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"cl128.log"
            for log in ("Traceback (most recent call last):", "reduced_evaluation_batch"):
                path.write_text('{"event": "calibrate"}\n'+log)
                with self.assertRaises(ValueError):
                    log_rows(path)

    def test_replay_progress_stays_inside_the_active_task(self):
        event = dict(event="generating", task="jugs", depth=4, rows=200, total=256, seconds=70.3)
        pending = ("replay", "cl001", 1000, "jugs")
        first = replay_progress(event, pending, (0, 0.))
        self.assertEqual(first, (200, 70.3))
        self.assertEqual(replay_progress(dict(event, rows=250, seconds=130.4), pending, first),
                         (250, 130.4))
        for key in (None, ("dev", *pending[1:]), (*pending[:3], "ab")):
            with self.assertRaisesRegex(ValueError, "generation progress"):
                replay_progress(event, key, (0, 0.))
        for change in (dict(rows=256), dict(rows=23), dict(depth=2), dict(seconds=32.5)):
            with self.assertRaisesRegex(ValueError, "generation progress"):
                replay_progress(dict(event, **change), pending, (0, 0.))
        with self.assertRaisesRegex(ValueError, "generation progress"):
            replay_progress(event, pending, first)

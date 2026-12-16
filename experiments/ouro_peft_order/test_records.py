"""Exercise count aggregation on fixture responses without touching an experiment run."""

from copy import deepcopy
from unittest import TestCase

from .archive import training_trace
from .audit import check_calibration
from .report import first_difference
from .protocol import TASKS, jobs
from .tables import derive, indices, last, pct


class Records(TestCase):
    def test_anchors(self):
        pos = indices()
        for e in (1, 3):
            for code in ("s", "o"):
                arm = code+str(e)
                self.assertEqual([pos[arm, t, e] for t in TASKS], [100*e*i for i in range(1, 11)])
            arm = "m"+str(e)
            self.assertEqual(min(pos[arm, t, e] for t in TASKS), 951 if e == 1 else 2978)
            self.assertEqual(max(pos[arm, t, e] for t in TASKS), 1000*e)

    def test_signed_counts(self):
        keys = [(a, g, t) for a, g, names in jobs() for t in names]
        answers, scores = {}, {}
        for a, g, t in keys:
            hits = set()
            if a == "o1" and t == TASKS[0]:
                hits = {3, 4} if g == last(a) else {1, 2, 3}
            if a == "s1" and t == TASKS[0] and g == last(a):
                hits = {4, 5, 6}
            answers[a, g, t] = [["Y" if i in hits else "N", i in hits, True, "stop", 1]
                                 for i in range(256)]
            scores[a, g, t] = dict(correct=len(hits), count=256, format_valid=256,
                                   length_stops=0, generated_tokens=256)
        tables = derive(answers, scores)
        r = next(x for x in tables.summary if x["arm"] == "o1")
        self.assertEqual([r[k] for k in ("A_correct", "F_correct", "lost", "gained")], [3, 2, 2, 1])
        self.assertEqual(r["F_minus_A_pp"], pct(-1))
        p = next(x for x in tables.pairs if x["task"] == "all" and x["left"] == "o1"
                 and x["right"] == "s1")
        self.assertEqual([p[k] for k in ("left_only", "right_only", "both", "neither")], [1, 2, 1, 2556])
        self.assertEqual((p["A_delta_pp"], p["change_delta_pp"], p["F_delta_pp"]),
                         (pct(3), pct(-4), pct(-1)))
        self.assertEqual(len(tables.observations), len(keys))

    def test_calibration(self):
        s = dict(readout_passes={"2": 2, "3": 2, "4": 2}, tokens=20,
                 tokens_by_depth={"2": 40, "3": 40, "4": 40}, rank=24,
                 trace_sum=100., captured_trace_sum=70., seconds=1.)
        check_calibration(s, 20)
        for key, value in (("trace_sum", float("nan")), ("captured_trace_sum", 110.),
                           ("rank", 8), ("tokens", 60), ("tokens_by_depth", {"4": 120})):
            broken = deepcopy(s)
            broken[key] = value
            with self.assertRaises(ValueError):
                check_calibration(broken, 20)

    def test_resume_log(self):
        def event(name, **kwargs):
            return dict(arm="s1", event=name, **kwargs)
        first = [event("loading", start=0), event("update", step=1), event("snapshot", step=100)]
        end = [event("update", step=101), event("complete", steps=1000)]
        events = first + [event("update", step=125), event("loading", start=100)]
        retained, starts = training_trace(events + end + [event("already_complete")], "s1")
        self.assertEqual(retained, first[1:] + end)
        self.assertEqual(starts, [1, 101])
        with self.assertRaises(ValueError):
            training_trace(first + [event("loading", start=200)], "s1")
        self.assertNotIn("None", first_difference("交叉熵", None))

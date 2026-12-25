import unittest

from experiments.loop_correction.metrics import summarize, pairs, diagnostic


def data():
    rows = {}
    def put(m, k, j, vals):
        rows[m,k,j] = [dict(value=v, trim=v, tokens=9, length=0, valid=1, cluster=i)
                       for i,v in enumerate(vals)]
    put("base",0,1,[0,0])
    put("mixed",2,1,[100,100])
    put("mixed",2,2,[50])
    for m in ("ours","inflora"):
        put(m,1,1,[100,0])
        put(m,1,2,[40])
        put(m,2,2,[60])
    put("ours",2,1,[0,100])
    put("inflora",2,1,[100,100])
    return rows


class Metrics(unittest.TestCase):
    @staticmethod
    def history_groups():
        # The last old task contributes the same measurement to both horizons.
        rows = []
        for i,k in [(1,2),(1,3),(2,3)]:
            for j in range(1,5):
                rows.append(dict(origin=i, after=k, group=j, covered=31 if j<4 else 0,
                                 predicted=0. if j<4 else None, fixed_delta=0. if j<4 else None,
                                 actual_delta=0. if j<4 else None))
        rows[0].update(predicted=-.3, fixed_delta=-1., actual_delta=-2.)
        rows[1].update(predicted=.2, fixed_delta=-1., actual_delta=-2.)
        rows[2].update(actual_delta=-1.)
        rows[8].update(fixed_delta=.5, actual_delta=-.6)
        return rows

    def test_margin_losses_use_the_training_constraint_as_one_observation(self):
        from experiments.loop_correction.metrics import margin_signs
        early, final = margin_signs(self.history_groups(),3)
        self.assertEqual((early["horizon"], final["horizon"]), ("next","final"))
        self.assertEqual((early["rows"], early["nonnegative"], early["missed"]), (6,5,3))
        self.assertEqual((early["fixed_decline"], early["new_rival_only"]), (1,2))
        self.assertEqual((final["rows"], final["nonnegative"], final["missed"]), (6,6,1))
        self.assertEqual((final["fixed_decline"], final["new_rival_only"]), (0,1))

    def test_margin_losses_reject_mismatched_positions_dates_and_competitors(self):
        from experiments.loop_correction.metrics import margin_signs
        for bad in (dict(covered=1), dict(after=3), dict(group=2), dict(actual_delta=0.1),
                    dict(predicted=float("nan"))):
            rows = self.history_groups()
            rows[0].update(bad)
            with self.assertRaises(ValueError):
                margin_signs(rows,3)

    def test_matrix_nonidentity_scores_are_computed_without_selection_on_hits(self):
        from experiments.loop_correction.metrics import operation
        a = [dict(cluster=i,identity_target=int(i==0),identity_output=int(i==0),
                  valid=1,value=100.*int(i!=3)) for i in range(5)]
        p = [dict(r) for r in a]
        p[1].update(value=0.,identity_output=1)
        p[2].update(value=0.,valid=0)
        p[3].update(value=100.)
        r = operation(p,a)
        self.assertEqual((r["identity"],r["require_change"],r["solved_change"]), (1,4,2))
        self.assertEqual((r["acquired_change"],r["dropped_copy"],r["dropped_invalid"]), (3,1,1))
        self.assertEqual((r["dropped_other"],r["new_change"]), (0,1))
        p[3].update(identity_output=1)
        with self.assertRaises(ValueError):
            operation(p,a)

    def test_losses_separate_invalid_from_valid_and_new_hits(self):
        from experiments.loop_correction.metrics import changes
        def vals(a,b,c,d):
            return [dict(value=100*v,valid=int(ok),length=int(cap),cluster=i)
                    for i,(v,ok,cap) in enumerate([a,b,c,d])]
        hit, miss, invalid = (1,1,0), (0,1,0), (0,0,1)
        before = vals(hit,hit,miss,invalid)
        after = vals(miss,invalid,hit,miss)
        delta = changes("binary_matrix",before,after)
        self.assertEqual((delta["lost"],delta["new"],delta["F"]), (2,1,25.))
        self.assertEqual((delta["lost_invalid"],delta["lost_valid"],delta["lost_length"]), (1,1,1))
        self.assertEqual((delta["loss"],delta["gain"]), (50.,25.))
        self.assertIsNone(changes("MeetingBank",before,after)["lost"])
        self.assertIsNone(changes("FOMC",before,after)["lost_valid"])
        with self.assertRaises(ValueError):
            changes("binary_matrix",before,after[::-1])
        after[2]["valid"] = 0
        with self.assertRaises(ValueError):
            changes("binary_matrix",before,after)

    def test_equal_task_weight_and_transitions(self):
        totals, tasks = summarize(data(), ["FOMC","MeetingBank"], ["ours","inflora"])
        self.assertEqual(totals["ours"]["A"],55.)
        self.assertEqual(totals["ours"]["P"],55.)
        self.assertEqual(totals["ours"]["U"],20.)
        self.assertEqual(totals["ours"]["learning"],35.)
        self.assertEqual(totals["ours"]["F_old"],0.)
        self.assertEqual(totals["inflora"]["F_old"],-50.)
        self.assertEqual(totals["mixed"]["P"],75.)
        self.assertEqual(tasks["ours"][0]["loss"],50.)
        self.assertEqual(tasks["ours"][0]["gain"],50.)
        self.assertEqual(tasks["ours"][0]["lost"],1)
        self.assertEqual(tasks["ours"][0]["new"],1)
        self.assertIsNone(tasks["ours"][1]["lost"])
        self.assertEqual(tasks["ours"][1]["learning"],20.)
        self.assertEqual(tasks["ours"][1]["F"],0.)

    def test_common_correct_and_cluster_resample(self):
        panel = data()
        comparison, tasks = pairs(panel, ["FOMC","MeetingBank"], "inflora", 100)
        self.assertEqual(comparison["P"], -25.)
        self.assertEqual(comparison["A"], 0.)
        self.assertEqual(comparison["F_old"],50.)
        self.assertEqual(comparison["common"],1)
        self.assertEqual(comparison["ours_lost"],1)
        self.assertEqual(comparison["ref_lost"],0)
        self.assertIsNone(tasks[1]["common"])
        self.assertEqual(comparison["P_loo_high"],0.)
        self.assertEqual(comparison["P_loo_low"],-50.)
        panel["ours",2,1][1]["cluster"] = 0
        with self.assertRaises(ValueError):
            pairs(panel, ["FOMC","MeetingBank"], "inflora", 100)

    def test_reject_incomplete_or_misaligned(self):
        panel = data()
        del panel["ours",1,1]
        with self.assertRaises(ValueError):
            summarize(panel, ["FOMC","MeetingBank"], ["ours","inflora"])
        panel = data()
        panel["ours",2,1] = panel["ours",2,1][:1]
        with self.assertRaises(ValueError):
            summarize(panel, ["FOMC","MeetingBank"], ["ours","inflora"])

    def test_late_hits_not_last_stage(self):
        panel = data()
        panel["ours",3,1] = panel["ours",1,1]
        stats = diagnostic(panel, "ours", 1, 3)
        self.assertEqual(stats["late"], 1)
        self.assertEqual(stats["late_lost"], 1)
        self.assertEqual(stats["initial_lost"], 0)
        self.assertEqual(stats["initial_recovered"], 1)
        self.assertEqual(stats["initial_retained_always"], 0)
        panel["ours",2,1].reverse()
        with self.assertRaises(ValueError):
            diagnostic(panel, "ours", 1, 3)

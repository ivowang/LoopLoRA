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
    def test_scale_differences_separate_retention_from_acquisition(self):
        from experiments.loop_correction.metrics import scale_differences
        tasks, frames = [], []
        for budget, a, p, end in ((64000,80.,70.,30.), (128000,90.,60.,40.)):
            for j,(A,P) in enumerate(((a,p),(end,end)),1):
                meta = dict(tag="test",method="ours",task=str(j),budget=budget)
                tasks.append(dict(meta,position=j,count=j,clusters=j,U=10.,learning=A-10.,
                                  A=A,P=P,F=A-P,mixed=20.+budget/64000))
                frames.append(dict(meta,j=j,rows=j,ids=str(j),prompts="same",cap=10,
                                   decoder="vllm",hardware="same"))
        pooled, rows = scale_differences(tasks,frames)
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]["retention_contribution"],-10.)
        self.assertEqual(rows[1]["retention_contribution"],0.)
        self.assertEqual([pooled[0][k] for k in ("delta_A","delta_F_old","retention_contribution",
                                                 "delta_P","delta_M","delta_gap")],
                         [10.,20.,-10.,0.,1.,-1.])
        with self.assertRaises(ValueError):
            scale_differences(tasks[:-1],frames)
        with self.assertRaises(ValueError):
            scale_differences(tasks+[tasks[-1]],frames)
        with self.assertRaises(ValueError):
            scale_differences(tasks,frames[:-1]+[dict(frames[-1],prompts="changed")])
        with self.assertRaises(ValueError):
            scale_differences(tasks[:-1]+[dict(tasks[-1],F=5.)],frames)

    def test_step_length_uses_written_motion_and_pools_before_dividing(self):
        from experiments.loop_correction.metrics import step_usage
        def row(i,radius,hit=0,used=1.,z=0.):
            return dict(stage=i,rows=2,radius=radius,budget_used=used,z_norm=z,conflicts=hit)
        evidence = dict(trajectory=[
                dict(stage=1,g=1,task="a"),
                dict(stage=2,g=3,task="b",rho=4.,first_seen=[1,0]),
                dict(stage=3,g=5,task="c",rho=4.,first_seen=[2,0])],
            steps=[{},row(2,8.,2,.5,1.),row(2,6.),row(3,0.,used=0.),row(3,2.,1,1.,.5)])
        pooled, rows = step_usage(evidence)
        self.assertEqual([r["stage"] for r in rows],[2,3])
        self.assertEqual((pooled["length"],pooled["squared"],pooled["depth_squared"]),(12.,56.,5.))
        self.assertAlmostEqual(pooled["active_pct"],50.)
        self.assertAlmostEqual(pooled["repeat_pct"],800/12)
        self.assertAlmostEqual(pooled["repeat_inactive_pct"],50.)
        self.assertAlmostEqual(pooled["active_within_repeat_pct"],25.)
        self.assertAlmostEqual(pooled["depth_squared_pct"],500/56)
        evidence["steps"][2]["z_norm"]=1.
        with self.assertRaises(ValueError):
            step_usage(evidence)
        evidence["steps"][2]["z_norm"]=0.
        evidence["steps"][1]["z_norm"]=3.
        with self.assertRaises(ValueError):
            step_usage(evidence)
        evidence["steps"][1]["z_norm"]=1.
        evidence["trajectory"][2]["rho"]=2.
        with self.assertRaises(ValueError):
            step_usage(evidence)

    def test_format_sensitivity_only_changes_two_letter_and_two_number_scores(self):
        from experiments.loop_correction.metrics import format_sensitivity
        names = ["C-STANCE","FOMC","MeetingBank","Py150","ScienceQA","NumGLUE-cm",
                 "NumGLUE-ds","20Minuten"]
        data = {}
        for j in range(1,9):
            for k in {j,8}:
                data["ours",k,j] = [dict(value=0.,trim=100.,first_right=int(k==8))]
        result = format_sensitivity(data,names,"ours")
        self.assertEqual(result["adjusted_A"],25.)
        self.assertEqual(result["adjusted_P"],50.)
        self.assertAlmostEqual(result["adjusted_F_old"],-200/7)
        mixed = {("mixed",k,j):r for (_,k,j),r in data.items() if k==8}
        result = format_sensitivity(mixed,names,"mixed")
        self.assertEqual(result["adjusted_P"],50.)
        self.assertEqual((result["adjusted_A"],result["adjusted_F_old"]),(None,None))

    def test_readout_sensitivity_uses_task_means_and_preserves_fixed_text_scores(self):
        from experiments.loop_correction.metrics import regrade_readout
        from experiments.long_training_retention.catalog import digest
        names = ["C-STANCE","FOMC","MeetingBank","Py150","ScienceQA","NumGLUE-cm",
                 "NumGLUE-ds","20Minuten"]
        original,probes = [],[]
        for j,name in enumerate(names,1):
            original.append(dict(task=name,count=j,repeat=0.,zero=0.))
            if j in (1,2,6,7):
                probes.append(dict(position=j,task=name,
                                   repeat=dict(scores=[0]*j,adjusted=[100]*j),
                                   zero=dict(scores=[0]*j,adjusted=[0]*j)))
            else:
                original[-1]["zero"] = 40.
        readout = dict(tag="ouro-trace",n=64000,stage=8,rows=original)
        source = dict(tag="ouro-trace",n=64000,readout=digest(readout),rows=probes)
        detail,total = regrade_readout(readout,source)
        self.assertEqual(len(detail),4)
        self.assertEqual((total["repeat"],total["zero"],total["adjusted_repeat"],
                          total["adjusted_zero"],total["adjusted_delta"]), (0,20,50,20,30))
        probes[0]["repeat"]["scores"] = [100]
        with self.assertRaises(ValueError):
            regrade_readout(readout,source)

    def test_choice_diagnostic_splits_losses_and_counts_all_eligible_questions(self):
        from experiments.loop_correction.metrics import choice_counts
        def cell(cluster,score,choice,hit,stopped):
            return dict(cluster=cluster,value=score,choice=choice,first_right=hit,stopped=stopped)
        start = [cell(i,100,1,1,1) for i in range(4)]+[cell(4,0,2,0,1)]
        last = [cell(0,100,1,1,1),cell(1,0,1,1,0),cell(2,0,2,0,1),
                cell(3,0,0,0,0),cell(4,0,1,1,0)]
        r = choice_counts(last,start)
        self.assertEqual((r["count"],r["valid"],r["exact"],r["first_right"],r["stopped"]), (5,4,1,3,2))
        self.assertEqual((r["lost"],r["lost_right"],r["lost_wrong"],r["lost_other"]), (3,1,1,1))
        self.assertIsNone(choice_counts(last)["lost"])
        with self.assertRaises(ValueError):
            choice_counts(list(reversed(last)),start)
        with self.assertRaises(ValueError):
            choice_counts([cell(0,0,1,1,1)])

    def test_choice_sensitivity_preserves_other_tasks_and_excludes_the_last_from_forgetting(self):
        from experiments.loop_correction.metrics import choice_sensitivity
        row = dict(A=60.,P=45.,F_old=20.)
        def answers(individuals):
            return [dict(count=n,exact=x,first_right=f) for n,x,f in individuals]
        a = answers([(10,4,5),(20,6,6)])
        p = answers([(10,0,4),(20,0,4)])
        x = choice_sensitivity(row,4,p,a)
        self.assertEqual((x["first_A"],x["first_P"]), (62.5,60.))
        self.assertAlmostEqual(x["first_F_old"],10/3)
        mixed = choice_sensitivity(dict(P=70.),4,p)
        self.assertEqual((mixed["first_A"],mixed["first_P"],mixed["first_F_old"]), (None,85.,None))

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

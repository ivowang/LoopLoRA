import unittest

from experiments.loop_correction.report import aggregate, coverage, compare_engines


class Report(unittest.TestCase):
    def test_paper_update_only_replaces_one_bounded_table_group(self):
        from experiments.loop_correction.report import paper_section
        text = "head\n<!-- correction-results -->\nold\n<!-- /correction-results -->\ntail"
        expected = text.replace("old","new")
        self.assertEqual(paper_section(text,"new\n"),expected)
        for bad in [text+text, "no markers",text[::-1]]:
            with self.assertRaises(ValueError):
                paper_section(bad,"new")

    def test_breakdown_of_conflicts_on_repeated_examples(self):
        from experiments.loop_correction.report import timing
        steps = [dict(rows=2,conflicts=c) for c in [3,0,4,0]]
        row = timing(steps,[2,1,0,0])
        self.assertEqual((row["unique"],row["fresh"],row["fresh_active"]), (3,2,1))
        self.assertEqual((row["repeat"],row["repeat_active"],row["last_active"]), (2,1,3))
        with self.assertRaises(ValueError):
            timing(steps,[3,1,0,0])
        with self.assertRaises(ValueError):
            timing(steps,[2,1,0])

    def test_readout_tables_require_a_matched_real_stage(self):
        from experiments.loop_correction.report import readout_tables
        task = dict(task="X",count=2,zero_changed_tokens=1,zero_changed_score=1,zero=0.,
                    repeat_changed_tokens=0,repeat_changed_score=0,deployed=50.,repeat=50.,
                    repeat_minus_zero=50.,deployed_minus_zero=50.)
        sample = dict(tag="test",n=1,stage=1,key="x",projection={"repeat":"fold"},
                      sizes=[dict(stage=1,sha="x",relative=.002)],rows=[task])
        frames = [dict(method="ours",k=1,task="X",rows=2,model="x",score=50.,projection="fold")]
        trajectory = [dict(weights="x")]
        rows, summary = readout_tables(sample,frames,trajectory)
        self.assertEqual(summary["repeat_minus_zero"],50.)
        self.assertEqual(summary["relative_pct"],.2)
        with self.assertRaises(ValueError):
            readout_tables(sample, frames, [dict(weights="y")])

    def test_grid(self):
        actions = ["base","ours","inflora","fisher","mixed"]
        keys = coverage(8, actions)
        self.assertEqual(len(keys), 1+8*8+(3*8-2)*2+8)
        self.assertIn(('base',0,1),keys)
        self.assertIn(('inflora',2,3),keys)
        self.assertIn(('ours',4,1),keys)

    def test_reject_changed_scale(self):
        row = dict(method="ours", k=1, j=1, score=53., task="FOMC",
                   values=[dict(cluster=0,value=100.),dict(cluster=1,value=0.)])
        obj = dict(entries=[row], names=['FOMC'])
        with self.assertRaises(ValueError):
            aggregate(obj, {("ours",1,1)})
        row['score'] = 50.
        panel = aggregate(obj, {("ours",1,1)})
        self.assertEqual(panel['ours',1,1][1]['value'],0.)
        obj['entries'].append(row)
        with self.assertRaises(ValueError):
            aggregate(obj, {("ours",1,1)})

    def test_identical_weights_generation_differences(self):
        r = dict(tag='test', n=1, names=['FOMC'])
        f = dict(method='ours', k=1, j=1, task='FOMC', cap=8, projection='key', model='pt', ids='pairs', prompts='q',
                 score=50., values=[dict(hash='a',value=100.),dict(hash='b', value=0.)])
        g = dict(f, score=100., values=[f["values"][0],dict(hash='c',value=100.)])
        val, = compare_engines(r|dict(entries=[f]), r|dict(entries=[g]))
        self.assertEqual(val['changed_score'],1)
        self.assertEqual(val['changed_tokens'],1)
        self.assertEqual(val['vllm_minus_native'],-50.)
        with self.assertRaises(ValueError):
            list(compare_engines(r|dict(entries=[f]), r|dict(entries=[g|dict(ids='other')])))

    def test_complete_fixture_to_markdown(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from experiments.loop_correction.archive import save_gz
        from experiments.loop_correction.report import run, ALL
        from experiments.long_training_retention.catalog import digest
        from looplora.crg_scoring import CRG_TASKS
        names = list(CRG_TASKS)
        self.assertEqual(len(names),10)
        cfg = dict(tag="ouro-crg",budget=64000,method="ours")
        def frames(keys):
            return [dict(method=m,k=k,j=j,task=names[j-1],projection="q",ids="idx",prompts="prompt",
                         hardware="same",decoder="test",
                         cap=10,model=f"weights{k}", score=50.,values=[dict(value=100.*i,trim=100.*i,
                         cluster=i,tokens=7,length=0,valid=1,identity_target=1-i,identity_output=0,
                         hash=f"answer{i}") for i in (0,1)]) for m,k,j in keys]
        ev = dict(tag="ouro-crg",n=64000,engine="vllm",names=names,entries=frames(coverage(10,ALL)))
        st = [dict(rows=2,tokens=8,micro=1,elapsed=j,stage=j,radius=1.,budget_used=1.,
                   conflicts=0,z_norm=0.) for j in range(1,11)]
        trajectory = [dict(stage=j,weights=f"weights{j}",task=name,calibration=[],conflicts=0,g=j,first_seen=[2],rho=.01,
                           peak_bytes=12,cal_seconds=1.,b=[],recomputed=dict(error=0.),rms=0.,max_abs=0.)
                      for j,name in enumerate(names,1)]
        train = dict(configuration=cfg,signature=digest(cfg),partial=False,steps=st,
                     trajectory=trajectory,step_hash=digest(st))
        with TemporaryDirectory() as folder:
            records = Path(folder)/"records"
            cell = records/"ouro-crg-64k"
            save_gz(cell/"vllm.json.gz",ev)
            save_gz(cell/"training.json.gz",train)
            save_gz(cell/"native.json.gz",ev|dict(engine="native",entries=frames(coverage(10,['ours'],True))))
            paper = records.parent/"paper.md"
            paper.write_text("<!-- correction-results -->\n<!-- /correction-results -->")
            run(records,paper=paper)
            for path in (records.parent/"README.md",paper):
                opening = path.read_text().split("|---",1)
                self.assertIn("分轮校正 A / P / 旧项 F", opening[0])
                self.assertIn("50.00 / 50.00 / 0.00", opening[1].splitlines()[1])
            self.assertIn("**50.00**", (records.parent/"ouro-crg-64k.md").read_text())
            self.assertEqual(len((records.parent/"decoders.csv").read_text().splitlines()),20)
            self.assertEqual(len((records.parent/"transitions.csv").read_text().splitlines()),46)
            self.assertEqual(len((records.parent/"endpoint-loss.csv").read_text().splitlines()),28)
            self.assertEqual(len((records.parent/"step-lengths.csv").read_text().splitlines()),10)
            self.assertIn("按步长统计", (records.parent/"README.md").read_text())
            page = (records.parent/"trajectories.html").read_text()
            self.assertIn("Ouro × CRG",page)
            self.assertNotIn("%%TRAJECTORY_DATA%%",page)
            self.assertNotIn("https://",page)
            self.assertNotIn("fetch(",page)
            probes = frames(coverage(10,["ours"],True)|{("ours",4,3)})
            save_gz(cell/"native.json.gz",ev|dict(engine="native",entries=probes,probes=[[4,3]]))
            run(records)
            self.assertEqual(len((records.parent/"decoders.csv").read_text().splitlines()),20)
            self.assertEqual(len((records.parent/"probes.csv").read_text().splitlines()),2)
            self.assertIn("事后复测", (records.parent/"ouro-crg-64k.md").read_text())
            save_gz(cell/"native.json.gz",ev|dict(engine="native",entries=probes,probes=[[4,4]]))
            with self.assertRaises(ValueError):
                run(records)
            save_gz(cell/"native.json.gz",ev|dict(engine="native",entries=frames(coverage(10,["ours"],True))))
            other = records/"ouro-crg-128k"
            cfg2 = dict(cfg,budget=128000)
            save_gz(other/"training.json.gz",dict(train,configuration=cfg2,signature=digest(cfg2)))
            save_gz(other/"vllm.json.gz",dict(ev,n=128000))
            run(records)
            self.assertEqual(len((records.parent/"scale-deltas.csv").read_text().splitlines()),4)
            self.assertEqual(len((records.parent/"scale-tasks.csv").read_text().splitlines()),31)

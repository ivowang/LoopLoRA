import copy
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from experiments.loop_adam import report as r
from experiments.lgr.metrics import digest


def synthetic(arm):
    decoder={'engine':'vllm'}
    names=[f't{j}' for j in range(10)]
    stages=[0] if arm=='base' else range(1,11)
    cells=[]
    for k in stages:
        for j,name in enumerate(names,1):
            bit=[int(k==j),1,0,0]
            m=dict(k=k,position=j,task=name,ids=str(j),score=sum(bit)/4,valid=[1]*4,
                   tokens=[5]*4,length=[0]*4,cap=8,prompts=str(j),hardware='A800',model=str(k),
                   rows_sha256=str((k,j)),projection_sha256=str(k),decoder=digest(decoder))
            m['pass']=bit
            cells.append(m)
    return dict(arm=arm,tasks=names,decoder=decoder,driver='a',cells=cells,tag='ouro-crg',
                schedule='fixed',budget=256000,training={'stages':[dict(weights=str(k),factors=str(k)) for k in stages]})


class ReportTests(unittest.TestCase):
    def test_regularizer_scale_is_a_quantile_of_preclip_ratios(self):
        rows=[dict(penalty_norm=p,norm=n) for p,n in [(0.,1.),(.1,.2),(3.,2.)]]
        ratios=r.penalty_scale(rows)
        self.assertEqual(ratios['pct_p50'],50.)
        self.assertEqual(ratios['over_100'],1)
        self.assertAlmostEqual(ratios['pct_p90'],130.)
        with self.assertRaises(ValueError):
            r.penalty_scale([dict(penalty_norm=.1,norm=0.)])

    def test_simultaneous_endpoint_radius_pools_matched_draws(self):
        # One pair of tasks, two questions per task and four common resamples.
        delta=np.array([[[1,0],[0,0]],[[0,0],[1,-1]]],dtype=float)
        draws=np.array([[[2,0],[0,2],[1,1],[1,1]],[[1,1],[1,1],[2,0],[0,2]]])
        self.assertEqual(r.endpoint_radius(delta,draws),50.)
        self.assertEqual(r.endpoint_radius(delta[:1],draws),25.)
        self.assertEqual(r.endpoint_radius(np.ones_like(delta),draws),0.)
        with self.assertRaises(ValueError):
            r.endpoint_radius(delta,draws[:1])
        with self.assertRaises(ValueError):
            r.endpoint_radius(delta,draws*2)

    def test_secondary_table_has_one_shared_endpoint_radius_and_matched_references(self):
        panels={a:np.zeros((10,10,2)) for a in r.ORDER}
        panels['lora-adam'][-1,2,0]=1
        panels['inflora-penalty'][-1,0,1]=1
        with TemporaryDirectory() as d:
            out=Path(d)
            r.native_comparisons(panels,list(range(10)),out)
            with (out/'adam.csv').open() as f:
                rows={p['candidate']:p for p in csv.DictReader(f)}
            self.assertEqual(len(rows),8)
            self.assertEqual(float(rows['lora-loop']['P']),-5)
            self.assertEqual(float(rows['inflora-penalty']['P']),5)
            self.assertEqual(float(rows['inflora-global']['P']),0)
            for name,item in rows.items():
                self.assertEqual(item['reference'],name.split('-')[0]+'-adam')
                self.assertEqual(float(item['P'])-float(item['simultaneous_lo']),5.)
                self.assertEqual(float(item['simultaneous_hi'])-float(item['P']),5.)

    def test_prefix_means_match_swanlab_and_exclude_tasks_not_yet_trained(self):
        from experiments.loop_adam.score_tracking import score_series
        x=np.zeros((10,10,256),dtype=np.uint8)
        for i in range(10):
            x[i,i,:128]=1
        x[0,1:]=1
        x[1,0,:64]=1
        x[2,0]=1
        x[2,1]=1
        expected=score_series({'loop':x.sum(axis=-1).tolist()},[f't{i}' for i in range(10)])
        rows=r.stage_scores(x)
        self.assertEqual(len(rows),10)
        self.assertEqual(rows[0]['seen'],50.)
        self.assertIsNone(rows[0]['forgetting'])
        self.assertEqual(rows[1]['forgetting'],25.)
        self.assertEqual(rows[2]['forgetting'],-50.)
        for i,row in enumerate(rows,1):
            self.assertEqual(row['stage'],i)
            self.assertEqual(row['examples'],25600*i)
            cloud=expected[f"step-{row['step']}"]
            for metric in ('immediate','seen','forgetting'):
                self.assertEqual(row[metric],cloud.get(f'{metric}/loop'))
        with self.assertRaises(ValueError):
            r.stage_scores(x[:-1])

    def test_turning_ceiling_uses_each_updates_projected_radius(self):
        # A half-radius movable component can at most rotate the full step by 60°.
        step=dict(stage=2,dim=3,accepted=True,motion=2.,radius=2.,movable=.5,shift=1.)
        self.assertIsNone(r.turning_limits([dict(step,accepted=False)]))
        stats=r.turning_limits([step,dict(step,stage=1),dict(step,accepted=False,movable=0)])
        self.assertEqual((stats['accepted'],stats['dim_min'],stats['dim_max']),(1,3,3))
        self.assertAlmostEqual(stats['limit_deg'],60.)
        self.assertAlmostEqual(stats['actual_deg'],60.)
        self.assertAlmostEqual(stats['chord_fraction'],1.)
        self.assertEqual(stats['actual_obtuse'],0)
        # Changing the signed angle at fixed dimension changes the available
        # and the realized motion separately. Use the actual logged length.
        steps=[dict(step,movable=1.,shift=1.8),dict(step,movable=.9,shift=.9),
               dict(step,movable=.25,shift=.45,motion=2.00001)]
        stats=r.turning_limits(steps)
        self.assertEqual((stats['accepted'],stats['possible_obtuse'],stats['actual_obtuse']),(3,2,1))
        self.assertAlmostEqual(stats['chord_fraction'],.9)
        self.assertAlmostEqual(stats['limit_deg'],np.degrees(2*np.arcsin(.9)))
        shifted=r.turning_limits(steps[2:])
        self.assertAlmostEqual(shifted['actual_deg'],np.degrees(np.arccos(
            (2**2+2.00001**2-(2*.45)**2)/(4*2.00001))))
        for invalid in [dict(movable=0),dict(movable=1.2),dict(dim=0),dict(shift=2.1),
                        dict(radius=0),dict(shift=np.nan)]:
            with self.assertRaises(ValueError):
                r.turning_limits([step | invalid])

    def test_numerical_reconstruction_is_not_a_step_constraint(self):
        data=[dict(g=1,split_error=.001,sum_error=1.3,accepted=False),
              dict(g=1601,split_error=.002,sum_error=1.1,accepted=True,shift=.0004),
              dict(g=1602,split_error=.003,sum_error=.004,accepted=True,shift=.9)]
        all_steps,starts,others=r.reconstruction(data)
        self.assertEqual((all_steps['count'],starts['count'],others['count']),(3,2,1))
        self.assertEqual((all_steps['max_sum_g'],others['max_sum_g']),(1,1602))
        self.assertEqual((starts['max_sum_shift'],others['max_sum_shift']),(0,.9))
        self.assertEqual(starts['large_sum'],2)
        self.assertEqual(starts['large_sum_max_shift'],.0004)
        self.assertEqual(others['large_sum_max_shift'],None)
        self.assertFalse(r.reconstruction([dict(g=1)]))
        with self.assertRaises(ValueError):
            r.reconstruction(data+[dict(g=3)])

    def test_partial_reports_are_symmetric_across_hosts(self):
        primary=('lora-adam','lora-loop','inflora-adam','inflora-loop')
        self.assertEqual(r.select_arms(True),primary)
        self.assertEqual(r.select_arms(),r.ORDER)
        self.assertEqual(r.select_arms(controls=['global']),primary[:2]+('lora-global',)+primary[2:]+('inflora-global',))
        self.assertEqual(len(r.select_arms(controls=['global','penalty'])),8)
        for bad in ([],['global','global'],['not-a-control'],['loop']):
            with self.assertRaises(ValueError):
                r.select_arms(controls=bad)
        with self.assertRaises(ValueError):
            r.select_arms(True,['global'])

    def test_history_gap_counts_only_seen_tasks_and_separates_arrival(self):
        a=np.zeros((10,10,4),dtype=float)
        b=a.copy()
        a[:,0,0]=b[:,0,0]=1
        a[0,1:,0]=1  # prospective questions do not count
        b[1:,0,0]=0
        b[1:,1,1]=1
        a[2:,1,2]=1
        a[9,9,[1,2]]=1
        task,stage=r.gap_path(a,b,[str(i) for i in range(10)])
        self.assertEqual([q['difference'] for q in stage],[0,0,1,1,1,1,1,1,1,3])
        self.assertEqual([q['immediate'] for q in stage[:3]],[0,-1,0])
        self.assertEqual([q['old_change'] for q in stage[:3]],[0,1,1])
        self.assertEqual([q['both_change'] for q in stage[:3]],[0,1,0])
        self.assertEqual([q['final'] for q in task],[1,0,0,0,0,0,0,0,0,2])
        self.assertEqual([q['common'] for q in task[:2]],[1,0])
        self.assertEqual(task[0]['common_gap'],1)
        self.assertEqual([task[0][q] for q in ('keep_both','keep_candidate','keep_reference','keep_neither')],
                         [0,1,0,0])
        self.assertIsNone(task[-1]['common_gap'])
        self.assertAlmostEqual(task[-1]['without'],100/36)
        with self.assertRaises(ValueError):
            r.gap_path(a,b[:8],list(range(10)))

    def test_count_and_norm_mass_have_separate_denominators(self):
        rejected=dict(reason='constraint',radius=.5,norm=3.,ce=.05,
                      proposed_norm_error=2.e-5,proposed_gain_error=1.e-7)
        data=[rejected,dict(rejected,proposed_gain_error=1.e-4),dict(reason='accepted',radius=9.)]
        x=r.precision(data)
        self.assertEqual(x['length_violations'],2)
        self.assertEqual(x['gain_violations'],1)
        self.assertEqual(x['joint_violations'],1)
        self.assertAlmostEqual(x['proposal_path_pct'],10.)
        self.assertAlmostEqual(x['count_pct'],200/3)
        self.assertIsNone(r.precision(data[2:]))

    def test_transition_telescope_and_common_items(self):
        names=list(map(str,range(10)))
        x=r.cube(synthetic('lora-adam'),4)
        y=x.copy()
        y[-1,0,0]=1
        y[-1,0,2]=1
        s=r.transitions(x,names,'lora-adam')
        self.assertEqual(len(s),45)
        self.assertEqual(sum(v['net'] for v in s),-9)
        rows,totals=r.joint(y,x,names,'lora-loop','lora-adam')
        self.assertEqual(totals['both'],1)
        self.assertEqual(totals['neither'],1)
        self.assertEqual(totals['n'],18)
        self.assertEqual(totals['end_gap'],2)
        self.assertEqual(sum(v['gap'] for v in rows),2)
        with self.assertRaises(ValueError):
            r.transitions(x[:-1],names,'bad')

    def test_different_acceptance_denominators(self):
        yes=dict(stage=2,accepted=True,dim=2,tangent=.1,movable=.5,shift=.4,norm_error=0.,
                 gain_error=0.,change=-2.,reason="accepted")
        no=dict(yes,accepted=False,change=0.,reason="proxy")
        stats=r.movement([no,yes,dict(no,stage=1)])
        self.assertEqual(stats["improvement_all"],1.)
        self.assertEqual(stats["improvement_accepted"],2.)
        self.assertIsNone(r.movement([no])["improvement_accepted"])

    def test_archived_reference(self):
        for name,expect in (('serial',[54.92,25.86,32.29]),('inflora',[55.20,54.92,.30])):
            folder=Path(__file__).resolve().parents[1]/'experiments/lgr/records/256000'
            data=json.loads(gzip.decompress((folder/(name+'.json.gz')).read_bytes()))
            matrix=r.cube(data)
            obj=r.summary(matrix)
            self.assertEqual([round(obj[k],2) for k in ('A','P','F')],expect)
            self.assertAlmostEqual(obj['A']-.9*obj['F'],obj['P'])

    def test_mask_and_forgetting(self):
        a,b,c=map(synthetic,('lora-adam','lora-loop','base'))
        r.check_panels([a,b,c],size=4)
        x=r.cube(a,size=4)
        s=r.summary(x)
        self.assertEqual(s['A'],50.)
        self.assertEqual(s['F'],25.)
        self.assertAlmostEqual(s['P'],27.5)
        self.assertEqual((s['lost'],s['won']),(9,0))
        y=x.copy()
        y[-1,0,2]=1
        p=r.paired(y,x)
        self.assertEqual(p['P'][0],2.5)
        self.assertAlmostEqual(p['F'][0],-25/9)
        self.assertAlmostEqual(p['P'][0],p['A'][0]-.9*p['F'][0])
        self.assertTrue(np.array_equal(r.before(x,r.cube(c,4)),np.tile([0,1,0,0],(10,1))))

    def test_no_unmatched_cells(self):
        a=synthetic('lora-loop')
        for key,value in [('model','stale'),('pass',[1,1,1,1]),('position',11),('valid',[0]*4),
                          ('prompts','stale'),('task','stale'),('decoder','old'),('rows_sha256','altered')]:
            b=synthetic('lora-adam')
            b['cells'][0][key]=value
            with self.assertRaises(ValueError):
                r.check_panels([a,b],size=4)
        bad=copy.deepcopy(a)
        bad['cells'].pop()
        with self.assertRaises(ValueError):
            r.cube(bad,4)

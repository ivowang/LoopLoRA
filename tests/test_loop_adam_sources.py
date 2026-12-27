import unittest
from types import SimpleNamespace


class InputSourceTests(unittest.TestCase):
    def test_source_report_checks_probe_and_reproduces_the_equal_mixture(self):
        from pathlib import Path
        from experiments.loop_adam import input_sources as s
        folder=s.HERE/'records'
        paths={h:folder/f'cumulative-{h}.json.gz' for h in s.HOSTS}
        archives={h:s.sha(path) for h,path in paths.items()}
        reference=s.read(paths['lora'])
        inputs=[dict(old=i['old'],questions=1600,positions=i['positions'],
                     seconds=1.,moment='1'*64) for i in reference['timing']]
        # Deliberately synthetic probe with all three responses equal. Original
        # measurements must still reproduce the historical two-host comparison.
        probes=[dict(old=i,stage=k,model=m,energy=1.,response=float(k))
                for k in range(2,11) for i in range(1,k) for m in s.cumulative.MODELS]
        obj=dict(driver=s.sha(Path(s.frozen_response.__file__)),timing=inputs,
                 archives=archives,rows={h:probes for h in s.HOSTS},elapsed=9.)
        def verify(data):
            return list(s.validate_probe(dict(data,checksum=s.digest(data)),folder))
        table=verify(obj)
        self.assertEqual(len(table),2*4*(45+9))
        self.assertTrue(all(row['reduction']==0 for row in table if row['source']=='frozen'))
        for patch in [dict(archives=dict(archives,lora='other')),dict(driver='bad'),
                      dict(timing=[inputs[0] | dict(positions=0)]+inputs[1:])]:
            with self.assertRaises(ValueError):
                verify(obj | patch)
        with self.assertRaises(ValueError):
            list(s.validate_probe(dict(obj,checksum='bad'),folder))

    def test_changing_inputs_only_replaces_the_numerator(self):
        from experiments.loop_adam.input_sources import contrast, crossing
        rows={}
        for i in [1,2]:
            # Reference exit energies of 1 and 3. Vary both the data source
            # and the method while keeping the pooled denominator at 4.
            for source,values in [('adam',(1.,3.)),('loop',(7.,1.)),('frozen',(1.,2.))]:
                for m,d in zip(('adam','loop','penalty'),(*values,2.)):
                    rows[i,3,m,source]=dict(response=d,energy=999. if m=='penalty' or source=='frozen'
                                              else 2.*i-1)
        a=contrast(rows,3,'adam')
        b=contrast(rows,3,'loop')
        p=contrast(rows,3,'pooled')
        f=contrast(rows,3,'frozen')
        self.assertEqual([v['denominator'] for v in (a,b,p,f)],[4.]*4)
        self.assertEqual([v['reduction'] for v in (a,b,p,f)],[-1.,3.,1.,-.5])
        self.assertEqual([v['penalty'] for v in (a,b,p,f)],[1.]*4)
        self.assertEqual(contrast(rows,3,'adam',1)['reduction'],-2.)
        self.assertEqual(crossing(a['reduction'],b['reduction']),.75)
        self.assertIsNone(crossing(1.,1.))
        self.assertIsNone(crossing(1.,2.))
        self.assertEqual(crossing(2.,0.),0.)
        self.assertEqual(crossing(0.,1.),1.)
        for args in [(3,'bad'),(3,'frozen',3)]:
            with self.assertRaises(ValueError):
                contrast(rows,*args)

    def test_probe_checks_base_and_every_branch(self):
        from experiments.loop_adam.frozen_response import check_empty
        layer=SimpleNamespace(updates=[],merged_weight=None,input_factor=None,output_factor=None)
        learner=SimpleNamespace(stage=0,depth=4,opt=None,check_base=lambda:None,
                                layers=dict.fromkeys(range(48),layer))
        check_empty(learner)
        for key in vars(layer):
            changed=vars(layer) | {key:[1]}
            learner.layers[42]=SimpleNamespace(**changed)
            with self.assertRaises(ValueError):
                check_empty(learner)
            learner.layers[42]=layer
        learner.stage=1
        with self.assertRaises(ValueError):
            check_empty(learner)

    def test_frozen_grid_has_all_45_distinct_cells_and_a_shared_first_exit(self):
        from experiments.loop_adam.frozen_response import check_rows
        rows=[dict(old=i,stage=k,model=m,response=float(k),energy=float(i))
              for k in range(2,11) for i in range(1,k) for m in ('adam','loop','penalty')]
        self.assertEqual(len(check_rows(rows)),135)
        # Equal first-task weights imply equal energies, not equal future maps.
        self.assertEqual(len(check_rows([rows[0] | dict(response=3.),*rows[1:]])),135)
        for patch in (dict(energy=2.),dict(response=-1.),dict(response=float('nan')),
                      dict(old=2),dict(model='penalty')):
            with self.assertRaises(ValueError):
                check_rows([rows[0] | patch,*rows[1:]])
        with self.assertRaises(ValueError):
            check_rows(rows[:-1])
        with self.assertRaises(ValueError):
            check_rows(rows+[rows[-1]])

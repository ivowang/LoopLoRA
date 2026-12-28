from copy import deepcopy
from statistics import mean

import pytest

from experiments.depth_reuse import scores as s


@pytest.mark.parametrize('arm,n,score', [
    ('lora',100,28.3203125),('inflora',100,50.9375),('fisher',100,54.21875),
    ('mixed',10,55.46875),('penalty',100,52.2265625),('historical',100,54.921875)])
def test_existing_crg_archives_are_separate_verified_panel_sources(arm,n,score):
    rows = s.existing(arm)
    assert len(rows)==n
    assert mean(r['score'] for r in rows if r['k']==10)*100==pytest.approx(score)
    assert all(len(r['values'])==256 and set(r['values'])<={0.,100.} for r in rows)
    assert all(r['cluster']==list(range(256)) for r in rows)
    assert s.validate('ouro-crg',arm,rows)==n*256


def test_expected_trace_panel_includes_nonuniform_clusters():
    x = s.panel('ouro-trace')
    assert len(x)==8
    assert sum(len(r['cluster']) for r in x)==1683
    assert len(set(x[6]['cluster']))==160


@pytest.mark.parametrize('field', ['values','score','decoder','hardware','k','position',
                                   'cap','tokens','ids','cluster','model','projection_sha256'])
def test_refuse_tampered_scores_and_metadata(field):
    rows = deepcopy(s.existing('inflora'))
    if isinstance(rows[0][field],list):
        rows[0][field][0]=555
    else:
        rows[0][field]=12
    with pytest.raises(ValueError):
        s.validate('ouro-crg','inflora',rows)


def test_reject_missing_and_out_of_order_cells():
    seq = s.existing('lora')
    for rows in (seq[1:], seq[::-1], seq+[seq[0]]):
        with pytest.raises(ValueError):
            s.validate('ouro-crg','lora',rows)
    with pytest.raises(ValueError):
        s.validate('ouro-crg','mixed',seq)
    with pytest.raises(ValueError):
        s.validate('ouro-crg','ours',s.existing('mixed'))


def test_first_generation_pair_requires_matching_text():
    rows = s.existing('inflora')
    assert s.same_first(rows,rows)==2560
    changed = deepcopy(rows)
    changed[4]['texts']='a'*64
    with pytest.raises(ValueError):
        s.same_first(rows,changed)


@pytest.mark.parametrize("arm,protocol", [('mixed','native'),('fisher','packed'),('historical','native')])
def test_reference_receipt_anchors_cutoffs_and_parents(arm,protocol):
    serial = arm!='mixed'
    data = dict(path='path.pt',method=arm,model='base')
    cfg = dict(arm=arm,tag='ouro-trace',compute=protocol,clock='stage' if serial else 'continuous',
               archive=dict(data,hashes=[str(k) for k in (range(1,9) if serial else [8])]))
    rows = []
    prior = 0
    for v in s.l.schedule('ouro-trace',protocol=='packed')[1]:
        if not serial and v['stage']!=8:
            continue
        rows.append(dict(v,source=protocol,training='external_archive',signature=s.digest(cfg),
                         optimizer_step=v['g']-prior,optimizer_step_source='archive_schedule',
                         archive=dict(data,fingerprint=str(v['stage']))))
        prior=v['g']
    s.check_reference(cfg,rows)
    for key,value in [('training','local'),('source','other'),('tokens',-5),('optimizer_step',-1),
                      ('archive',dict(data,fingerprint='untracked'))]:
        changed = deepcopy(rows)
        changed[-1][key]=value
        with pytest.raises(ValueError):
            s.check_reference(cfg,changed)

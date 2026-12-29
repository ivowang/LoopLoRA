from pathlib import Path

import pytest

from experiments.depth_reuse import report as r, audit, analysis as a, scores


def baseline(arm):
    d = audit.verify('crg',arm)
    d.update(metrics=a.analyze(d['cells']))
    return d


def test_table_keeps_mixed_as_endpoint_and_omits_diagnostic_and_secondary():
    arms = {name:baseline(name) for name in ('mixed','inflora','penalty','historical')}
    arms['current-off']={}
    table = r.totals(arms,scores.MAIN)
    assert '50.94' in table and '55.47' in table and '51.02' in table
    assert '54.92' not in table and '52.23' not in table and '关闭' not in table
    assert len([x for x in table.splitlines() if 'Mixed' in x and '—' in x])==1


def test_matrices_keep_all_task_columns_and_names():
    text = r.matrices('crg',{'mixed':baseline('mixed'),'inflora':baseline('inflora')})
    assert 'base_conversion' in text and 'jugs' in text
    assert '01 · base_conversion' in text and '10 · ab' in text
    assert '3.91' in text
    assert sum(1 for line in text.splitlines() if line.startswith('| ') and ' · ' in line)==10
    assert text.count('混合终点')==1


def test_generate_and_verify_archived_subset_without_torch_or_live_data(tmp_path):
    checked = {'crg':{name:baseline(name) for name in ('lora','inflora','fisher','mixed')}}
    r.render(checked,tmp_path,False)
    paths = list(tmp_path.rglob('*.md'))
    assert len(paths)>=5
    for path in paths:
        text=path.read_text()
        assert '/data0' not in text and '/root' not in text and 'nan' not in text
    assert '4/8' in (tmp_path/'README.md').read_text()
    r.render(checked,tmp_path,True)
    with (tmp_path/'crg'/'matrices.md').open('a') as f:
        f.write('x')
    with pytest.raises(ValueError):
        r.render(checked,tmp_path,True)


def test_reject_missing_arms_before_final_publication(tmp_path):
    with pytest.raises(ValueError):
        r.collect(tmp_path,strict=True)
    assert not list(tmp_path.iterdir())


def test_shifts_distinguish_same_host_and_other_training_machines():
    base=baseline('inflora')
    arms={'ours':dict(base,arm='ours'),'inflora':base,'fisher':baseline('fisher')}
    d=r.contrasts('crg',arms,draws=100)
    assert d['inflora']['P']==0. and d['inflora']['ci']['P']==(0.,0.)
    assert d['fisher']['P']==pytest.approx(-3.28125)
    assert not d['fisher']['ci']


def test_reference_dispersion_is_separate_from_the_estimated_method_effect():
    page = r.context({'inflora':baseline('inflora'),'historical':baseline('historical'),
                      'penalty':baseline('penalty')})
    assert '102' in page and '74' in page and 'binary_alternation' in page
    assert '1.22' in page
    assert r.context({'inflora':baseline('inflora')})==''


def test_small_scale_results_link_only_after_their_summary_exists(tmp_path):
    path = tmp_path/'forecast/locality/README.md'
    assert 'forecast/locality/README.md' not in r.main_page({},tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text('results')
    assert 'forecast/locality/README.md' in r.main_page({},tmp_path)


def test_fixed_crg_task_removal_uses_the_same_task_across_arms():
    arms={m:baseline(m) for m in ('mixed','inflora','historical')}
    arms['bounded']={}
    results=r.without_binary(arms)
    assert set(results)=={'mixed','inflora','historical'}
    assert results['inflora']['all_correct']==1304 and results['inflora']['remaining']==1181
    assert results['historical']['all_correct']==1406 and results['historical']['remaining']==1209
    assert results['historical']['P']==pytest.approx(1209/23.04)
    assert results['inflora']['A']==pytest.approx(1183/23.04)
    assert results['mixed']['A'] is None and results['mixed']['remaining']==1236
    text=r.context(arms)
    assert '52.47' in text and '51.26' in text
    assert '按响应上限缩放' not in text


def test_audited_native_costs_have_matching_training_clocks_and_factor_sizes():
    for arm,size,seconds,rows in [('inflora',60.,12797.29,0),('lora',6.,12758.73,0),
                                 ('penalty',60.,12839.17,14400)]:
        x=r.native_cost(arm)
        assert x['mib']==size and x['dt']==pytest.approx(seconds,abs=.01) and x['extra']==rows
    with pytest.raises(ValueError):
        r.native_cost('historical')
    t=r.l.load(r.l.ROOT/'crg/ours-training.json.gz')
    assert r.factor_mib('ours',t['stages'])==174.75
    d=r.calibration_cost('crg',t)
    assert d['rows']==1152 and d['tokens']==21694
    assert d['history']==pytest.approx(118.67,abs=.01)
    assert d['gradient']==pytest.approx(121.38,abs=.01)


def test_old_response_by_depth_uses_ratio_of_energy_totals():
    root=r.l.ROOT/'crg'
    tape=r.l.load(root/'ours-training.json.gz')
    samples=audit.responses(tape,r.l.load(root/'ours-response.json.gz'))
    rows=r.by_depth(dict(arm='ours',tag='ouro-crg',response=samples))
    assert len(rows)==9 and rows[6]['stage']==8
    assert rows[6]['late_share']==pytest.approx(.9727,abs=1.e-4)
    assert sum(rows[6][f'extra_{i}'] for i in range(1,5))==pytest.approx(1.6845651)
    assert sum(rows[6][f'shared_{i}'] for i in range(1,5))==pytest.approx(8.2446226)
    with pytest.raises(ValueError):
        r.by_depth(dict(arm='ours',tag='ouro-crg',response=samples[:-1]))


def test_first_real_branch_response_uses_its_own_transition_and_omits_untrained_columns():
    data=baseline('ours')
    page=r.response_page('crg',{'ours':data})
    assert 'binary_matrix -49.61' in page and '97.3%' in page
    off={'cells':[dict(x,method="current-off") for x in data["cells"]]}
    arms={'ours':data,'current-off':off}
    assert 'rotate_matrix | binary_matrix | 96.88 | 47.27 | 47.27' in r.intervention_page('crg',arms)
    csv=r.data_files(arms)
    assert len(csv['transition-parts.csv'].splitlines())==55
    assert len(csv['response-by-depth.csv'].splitlines())==10


def test_mixed_decomposition_uses_completed_trajectories_excluding_inference_probes():
    arms = {name:baseline(name) for name in ('lora','inflora','fisher','mixed')}
    arms['bounded'] = arms['current-off'] = {}
    gaps = r.mixed_comparisons('crg',arms)
    assert list(gaps)==['lora','inflora','fisher']
    assert gaps['lora']['total']==pytest.approx(55.46875 - 28.3203125)
    assert gaps['lora']['down']==['binary_matrix','rotate_matrix']
    assert gaps['lora']['fraction']==pytest.approx(166.796875/272.265625)
    assert '61.3%' in r.mixed_page('crg',gaps)
    assert not r.mixed_comparisons('crg',{'lora':arms['lora']})

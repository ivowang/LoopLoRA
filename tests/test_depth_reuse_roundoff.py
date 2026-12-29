"""Check the orthogonal supplement's near-null response diagnostic."""
import copy
import pytest
import torch

from experiments.depth_reuse import audit, response, roundoff


def example(negative=1.e-8, scale=1.):
    a = torch.eye(3)[:2].repeat(4, 1, 1)
    a[0] *= scale
    h = torch.eye(3).repeat(4, 1, 1)
    h[:, :2, :2] *= .001
    h[0, 0, 1] = h[0, 1, 0] = .001 + negative
    return a, torch.eye(3)[:, :2], h, 0, 2


def test_original_inputs_and_energies_never_repaired():
    args = example()
    sig = response.project(*args)
    with pytest.raises(ValueError, match='Indefinite'):
        response.values(sig)
    ext = roundoff.project(*args)
    assert ext['input'] == sig['input'] and ext['output'] == sig['output']
    assert 0 < ext['roundoff']['relative'][0] < 2**-24
    assert ext['roundoff']['relative'][1:] == [0.]*3
    roundoff.check(ext)
    assert roundoff.values(ext) == audit.decompose(sig)
    with pytest.raises(ValueError):
        roundoff.check(sig)
    for name in ('relative', 'moment_norm', 'sigma_min'):
        bad = copy.deepcopy(ext)
        bad['roundoff'][name][0] *= 2
        with pytest.raises(ValueError):
            roundoff.check(bad)
    ext['roundoff']['source'] = '0'*64
    with pytest.raises(ValueError):
        roundoff.check(ext)


def test_only_when_original_input_is_indefinite_and_within_fp32_resolution():
    args = example(negative=0.)
    assert roundoff.project(*args) == response.project(*args)
    with pytest.raises(ValueError):
        roundoff.project(*example(negative=2.e-7))
    args = example()
    with pytest.raises(ValueError):
        roundoff.project(args[0], args[1], args[2].double(), *args[3:])
    sig = roundoff.project(*args)
    sig['output'][0][1] = sig['output'][1][0] = 2.
    with pytest.raises(ValueError):
        roundoff.values(sig)
    sig = roundoff.project(*args)
    sig['input'][1][0][1] = float('nan')
    with pytest.raises(ValueError):
        roundoff.values(sig)


def test_nontrivial_singular_scale_used():
    e = roundoff.project(*example(scale=.5))
    assert e['roundoff']['sigma_min'][0] == pytest.approx(.5)
    assert e['roundoff']['relative'][0] == pytest.approx(
        roundoff.project(*example())['roundoff']['relative'][0], rel=1.e-6)


def test_asymmetric_near_null_moment_does_not_get_a_certificate():
    args = example()
    args[2][0, 0, 1] += 1.e-8
    with pytest.raises(ValueError):
        roundoff.project(*args)

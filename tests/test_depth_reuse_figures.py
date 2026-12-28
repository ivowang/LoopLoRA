import numpy as np
import pytest

from experiments.depth_reuse import figures as f, scores as s


def test_forecast_views_cover_all_methods_and_signed_effects():
    labels,cube = f.predictions('ouro-crg',1.e-5)
    assert len(labels)==9 and cube.shape==(9,3,3)
    assert cube[:,0,0].mean()==pytest.approx(131.6394,abs=.0001)
    assert cube[:,0,1].mean()==pytest.approx(.1112,abs=.0001)
    assert np.sum(cube[:,0,1]>0)==4 and np.sum(cube[:,0,2]>0)==0
    with pytest.raises(ValueError):
        f.predictions('ouro-crg',.001)


def test_retention_grid_masks_untrained_tasks():
    entries=s.existing('inflora')
    matrix=f.retention(entries)
    assert matrix.shape==(10,10)
    assert np.isnan(matrix[2,3]) and not np.isnan(matrix[4,2])
    assert np.diag(matrix).tolist()==[0.]*10
    assert matrix[-1].mean()==pytest.approx(-.078125)
    with pytest.raises(ValueError):
        f.retention(s.existing('mixed'))

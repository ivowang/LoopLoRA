from copy import deepcopy
import pytest


def test_sd_figure_uses_all_cuts_and_checks_the_decomposition():
    from experiments.shared_loop.figures import sd_figure_data, read_csv
    source = read_csv("sd-transitions.csv")
    contrasts = read_csv("sd-contrasts.csv")
    data = sd_figure_data(source,contrasts)
    assert len(data) == 4
    assert sum(len(k) for k in data.values()) == 32
    for key in ("old","new","net","current_on","stage"):
        rows = deepcopy(source)
        rows[0][key] = "101"
        with pytest.raises(ValueError):
            sd_figure_data(rows,contrasts)
    with pytest.raises(ValueError):
        sd_figure_data(source[:-1],contrasts)
    with pytest.raises(ValueError):
        sd_figure_data(source,contrasts[1:])

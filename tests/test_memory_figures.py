import json

import pytest

from experiments.working_memory.breakdown import compact
from experiments.working_memory.report import control
from experiments.working_memory import figures


def test_offline_renderer_keeps_exact_values_and_escapes_tags():
    data, record = control("inkling", "trace", "inflora")
    body = compact(data["order"], record["matrix"], record["metrics"])
    example = {"runs": {"inkling-trace": {"order": data["order"], "series": {"inflora": body}}},
               "labels": {"inflora": "</script>"}}
    page = figures.html(example)
    payload = page.split('id="records">', 1)[1].split("</script>", 1)[0]
    assert json.loads(payload) == example
    assert "__RECORDS__" not in page
    assert 'src="http' not in page


def test_plot_inputs_require_reconciled_scores():
    data, record = control("ouro", "crg", "inflora")
    series = compact(data["order"], record["matrix"], record["metrics"])
    figures.check(series, 10)
    with pytest.raises(ValueError):
        figures.check(series | {"bwt": 100.}, 10)
    with pytest.raises(ValueError):
        figures.check(series, 8)


def test_interval_plot_recomputes_the_matched_effect_and_components():
    panel = {"order": ["first", "last"], "series": {
        "wm-inflora": {"average": 24., "immediate": 20., "bwt": 8.},
        "inflora": {"average": 22., "immediate": 21., "bwt": 2.}}}
    effect = {"A": {"delta": 2., "prompt_lower": -1., "prompt_upper": 5.},
              "I": {"delta": -1.}, "BWT": {"delta": 6.}}
    assert figures.interval_row(panel, "inflora", effect) == (-1., 5., 2., -1., 3.)
    panel["series"]["wm"] = panel["series"]["wm-inflora"]
    assert figures.interval_row(panel, "inflora", effect, treatment="wm") == (-1., 5., 2., -1., 3.)
    effect["A"]["prompt_lower"] = 6.
    with pytest.raises(ValueError):
        figures.interval_row(panel, "inflora", effect)
    effect["A"].update(prompt_lower=1., delta=2.5)
    with pytest.raises(ValueError):
        figures.interval_row(panel, "inflora", effect)

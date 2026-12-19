"""Use the published baseline and synthetic task scores only as in-memory fixtures."""
import pytest
from .cross_model import compare, points, publish, read_table, relation
from .protocol import GRID, settings


def test_reference_scores():
    original = points("ouro-crg")
    assert tuple(original) == GRID
    steps, tokens, data = original[1000]
    assert (steps, tokens) == (60, 17518)
    assert data["binary_alternation"] == (28.515625, 0)
    assert sum(s-m for m,s in data.values()) / 10 == -5.15625


@pytest.mark.parametrize("a,b,name", [
    (-1.,-2.,"both_mixed"), (1.,1.,"both_sequential"), (-1e-9,1e-9,"opposite"),
    (0.,-1.,"one_tied"), (0.,0.,"both_tied"),
])
def test_direction(a,b,name):
    assert relation(a,b) == relation(b,a) == name


def test_matching_budget(tmp_path):
    tasks = settings("inkling-trace")[2]
    same = {t:(25., 30.) for t in tasks}
    other = {t:(30., 25.) for t in tasks}
    other[tasks[0]] = (25., 25.)
    other[tasks[1]] = (25., 31.)
    x = {1000:(64,62317,same), 2000:(128,123885,same)}
    y = {1000:(64,57655,other)}
    macro, detail = compare("trace",x,y)
    assert len(detail) == 8 and len(macro) == 1
    r, = macro
    assert r["opposite"] == 6 and r["one_tied"] == r["both_sequential"] == 1
    assert r["ouro_delta_pp"] == 5 and r["inkling_delta_pp"] == -3
    assert r["ouro_target_tokens"] == 62317 and r["inkling_target_tokens"] == 57655
    publish(tmp_path, "trace", macro, detail)
    assert "1/10" in (tmp_path/"README.md").read_text()
    table = read_table(tmp_path,"tasks")
    assert len(table) == 8
    assert all(float(t["ouro_without_task_pp"]) == 5 for t in table)
    # TRACE task counts vary. A removed task leaves seven equally weighted scores.
    assert [float(t["inkling_without_task_pp"]) for t in table] == pytest.approx(
        [-24/7, -30/7] + [-19/7]*6)
    with pytest.raises(ValueError, match="final budgets"):
        compare("trace",x,y,final=True)
    with pytest.raises(ValueError, match="update mismatch"):
        compare("trace",x,{1000:(63,57655,other)})
    with pytest.raises(ValueError, match="Task"):
        compare("trace",x,{1000:(64,57655,{tasks[0]:(25.,25.)})})


@pytest.mark.parametrize("task,bad", [("C-STANCE",""), ("FOMC","257"), ("MeetingBank","0")])
def test_score_schema(monkeypatch, task, bad):
    from . import cross_model
    def damaged(folder, name):
        table = read_table(folder, name)
        if name == "scores":
            next(r for r in table if r["task"] == task)["correct"] = bad
        return table
    monkeypatch.setattr(cross_model, "read_table", damaged)
    with pytest.raises(ValueError, match="success count"):
        points("ouro-trace", folder=cross_model.HERE/"report"/"ouro-trace-packed")

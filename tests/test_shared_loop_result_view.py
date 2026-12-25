from copy import deepcopy
import json

import pytest

from experiments.shared_loop import result_view as view


A = [[90, 0, 11], [80, 75, 34], [60, 60, 75]]
B = [[80, 3, 15], [80, 85, 27], [50, 50, 80]]


def test_index_describes_the_full_grid_and_keeps_every_score(tmp_path):
    root = tmp_path / "overview.md"
    root.write_text("# 共享跨轮 Q/V 适配实验\n\n末项只经历一次读出。\n\n| 0.123 |\n")
    for key in view.SETTINGS:
        (tmp_path / key).mkdir()
        (tmp_path / key / "README.md").write_text("按行查看各次更新后的知识保留\n\n| 1.234 |\n")
    view.update_index(tmp_path)
    first = root.read_text()
    assert "末任务的即时分与最终分相同" in first
    assert "| 0.123 |" in first and "trajectories.html" in first
    view.update_index(tmp_path)
    assert first == root.read_text()
    for key in view.SETTINGS:
        text = (tmp_path / key / "README.md").read_text()
        assert "阶段结束时的全部任务得分" in text and "| 1.234 |" in text


def test_evaluation_before_acquisition_is_displayed_but_does_not_contribute():
    assert view.measures(A) == {"F":65., "I":80., "L":22.5, "oldI":82.5, "oldF":60., "last":75.}
    copy = deepcopy(A)
    copy[0][1] = 99.
    assert view.measures(copy) == view.measures(A)
    assert view.effects(copy,B) == view.effects(A,B)
    assert view.changes(A) == [-10.,-17.5]


def test_old_task_changes_explain_final_gap_with_switch_specific_weights():
    rows = view.effects(A,B)
    assert [r["stage"] for r in rows] == [2,3]
    assert [r["delta_old"] for r in rows] == [-10.,15.]
    assert [r["contribution"] for r in rows] == pytest.approx([-10/3, 10])
    assert view.measures(A)["I"]-view.measures(B)["I"]+sum(r["contribution"] for r in rows) == pytest.approx(5.0)
    assert sum(r["contribution"] for r in view.effects(B,A)) == pytest.approx(-20/3)


@pytest.mark.parametrize("matrix", [[],[[1]], [[1,2],[1]], [[1,2],[-.1,3]], [[1,2],[3,101]],
                                    [[1,2],[3,float("nan")]]])
def test_empty_invalid_or_non_square_matrix_rejected(matrix):
    with pytest.raises(ValueError):
        view.measures(matrix)


def fixture(matrix, name):
    tasks = ["a","b","c"]
    record = {"order":tasks, "model":"ouro", "benchmark":"trace", "arm":name,
              "summary":view.measures(matrix), "predictions":36, "matrix":{}}
    for i,row in enumerate(matrix,1):
        record["matrix"][str(i)] = {t:dict(count=j+3,ids_sha256=f"{j}"*64,score=v/100)
                                    for j,(t,v) in enumerate(zip(tasks,row,strict=True))}
    return record


def test_pair_requires_same_prompt_identities_order_and_full_population():
    a,b = fixture(A,"lag"),fixture(B,"lora")
    packet = view.compact(a, "ouro","trace","lag")
    other = view.compact(b,"ouro","trace","lora")
    assert packet["matrix"] == A and packet["counts"] == [3,4,5]
    view.aligned(packet, other)
    for key in ("ids","counts","order"):
        wrong = other | {key:list(reversed(other[key]))}
        with pytest.raises(ValueError):
            view.aligned(packet,wrong)
    for key,over in (("arm","other"),("model","inkling"),("benchmark","crg"),("predictions",37),
                     ("summary",a["summary"] | {"F":99.})):
        with pytest.raises(ValueError):
            view.compact(a | {key:over}, "ouro","trace","lag")
    b["matrix"]["3"]["b"]["ids_sha256"] = "f"*64
    with pytest.raises(ValueError):
        view.compact(b,"ouro","trace","lora")


def test_interval_points_are_paired_and_verified_for_every_metric():
    data = {"lag":A,"lora":B}
    values = {k:[v-view.measures(B)[k],-99.,99.] for k,v in view.measures(A).items()}
    view.check_pair(data,"lag/lora",values)
    for invalid in ({"I":[0.,-99.,99.]},{"F":[5.,7.,2.]},{"last":[-5.,float("nan"),1.]}):
        with pytest.raises(ValueError):
            view.check_pair(data,"lag/lora", values | invalid)


def test_full_cohort_includes_simple_sd_control_and_matches_interval_design():
    assert len(view.pairs()) == 29
    assert ("lag-sd-lora","protect-sd-lora") in view.pairs()
    assert ("lag","ours-rank8") in view.pairs()
    assert len(view.LABELS) == 10
    assert len(view.SETTINGS) == 4


def test_no_external_requests_and_escape_embedded_payload():
    data = {"label":"</script> <img src=x>"}
    out = view.page(data)
    assert "<img src=x>" not in out and "fetch(" not in out and "<script src" not in out
    raw = out.split('<script type="application/json" id="results">')[1].split("</script>")[0]
    assert json.loads(raw) == data

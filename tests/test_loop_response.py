import json

import pytest
import torch
from torch.nn import functional as F

from looplora.adapters import Basis
from looplora.loop_response import ResponseAdapter, ResponseHistory, budget_scale


def part(tied=False):
    return ResponseAdapter(2, 2, Basis("independent", 4, continuation="zero"),
                           device="cpu", tied=tied)


def initialize(adapter):
    direction = torch.tensor([[1.], [0.]])
    adapter.start_task(1, directions=(direction, direction))
    return adapter.active


def anchor():
    return {"left": torch.eye(2), "right": torch.eye(2), "cores": {
        2: torch.tensor([[[[1., 0.], [0., 0.]], [[1., 0.], [0., 0.]],
                          [[0., 0.], [0., 0.]], [[0., 0.], [0., 0.]]]]),
        4: torch.tensor([[[[1., 0.], [0., 0.]]] * 4]),
    }}


def test_same_atoms_can_cancel_two_readouts_with_unchanged_energy():
    adapter = part()
    initialize(adapter)
    adapter.finish_task()
    adapter.history.append(anchor())
    current = initialize(adapter)
    with torch.no_grad():
        current.coefficients[:, 0] = torch.tensor([.1, -.1, .1, -.1])
    joint = ResponseHistory([adapter], diagonal=False, budget=.02, radius=2)
    diagonal = ResponseHistory([adapter], diagonal=True, budget=.02, radius=2)
    assert joint.penalty().item() == pytest.approx(0)
    assert diagonal.risks().tolist() == pytest.approx([.01, .02])
    with torch.no_grad():
        current.coefficients.fill_(.1)
    assert joint.risks().tolist() == pytest.approx([.02, .08])
    assert joint.retract()["scale"] == pytest.approx(.5, rel=2e-4)
    assert joint.risks().max().item() <= .02


def test_history_keeps_cumulative_signed_response_from_each_anchor():
    adapter = part(tied=True)
    initialize(adapter)
    adapter.finish_task()
    adapter.history.append(anchor())
    previous = initialize(adapter)
    with torch.no_grad():
        previous.coefficients.fill_(.025)
    adapter.finish_task()
    adapter.history.append(anchor())
    current = initialize(adapter)
    with torch.no_grad():
        current.coefficients.fill_(-.025)
    history = ResponseHistory([adapter], diagonal=False, budget=.02, radius=2)
    assert history.risks().tolist() == pytest.approx([0., 0., .00125, .005])


def test_retraction_includes_the_signed_cross_term_and_degenerate_rows():
    inherited = torch.tensor([[.1, 0.], [.1, 0.], [0., 0.]])
    candidate = torch.tensor([[.2, 0.], [-.2, 0.], [0., 0.]])
    scales = budget_scale(inherited, candidate, .02)
    assert scales.tolist() == pytest.approx([.5, 1., 1.])


def test_update_rms_counts_projections_with_different_output_widths():
    square = part()
    rect = ResponseAdapter(2, 1, Basis("independent", 4, continuation="zero"), device="cpu", tied=False)
    with torch.no_grad():
        initialize(square).coefficients.fill_(1.)
        rect.start_task(1, directions=(torch.ones(1, 1), torch.tensor([[1.], [0.]])))
        rect.active.coefficients.fill_(3.)
    history = ResponseHistory([square, rect], diagonal=False, budget=.02, radius=1)
    assert history.retract()["scale"] == pytest.approx(5 ** -.5)
    assert rect.active.coefficients[0].item() == pytest.approx(3 / 5 ** .5)


def test_folded_and_trainable_steps_use_the_same_preserved_prefix():
    adapter = part()
    active = initialize(adapter)
    with torch.no_grad():
        active.coefficients[:, 0] = torch.tensor([.2, -.4, .5, .6])
    x = torch.tensor([[2., 3.]])
    adapter(x, 2).sum().backward()
    assert active.coefficients.grad.flatten().tolist() == pytest.approx([0., 2., 0., 0.])
    wanted = [adapter(x, step).detach() for step in (1, 2, 3, 4)]
    adapter.finish_task()
    adapter.history.append(anchor())
    replica = part()
    replica.restore(adapter.export())
    replica.set_folded(True)
    for step, expected in enumerate(wanted, 1):
        torch.testing.assert_close(replica(x, step), expected)


def test_zero_probes_measure_dense_weight_derivatives():
    adapter = part()
    x = torch.tensor([[2., 3.]])
    left = torch.tensor([[1.], [2.]])
    right = torch.tensor([[3.], [4.]])
    probe_left, probe_right = adapter.start_range_probe(left, right)
    adapter(x, 2).sum().backward()
    full = torch.ones(2, 1) @ x
    torch.testing.assert_close(probe_left.grad[1], left.T @ full)
    torch.testing.assert_close(probe_right.grad[1], full @ right)
    adapter.stop_probe()
    core = adapter.start_core_probe(left, right)
    adapter(x, 4).sum().backward()
    torch.testing.assert_close(core.grad[3], left.T @ full @ right)
    adapter.stop_probe()


def test_shared_vllm_projection_keeps_the_full_round_schedule():
    from looplora.training import METHODS
    from looplora.vllm_backend import projection_state

    adapter = part()
    active = initialize(adapter)
    with torch.no_grad():
        active.coefficients[:, 0] = torch.tensor([.2, -.4, .5, .6])
    x = torch.tensor([[2., 3.]])
    adapter.finish_task()
    adapter.history.append(anchor())
    weight = torch.eye(2)
    shared, factors = projection_state(weight, {"all": adapter.export()}, METHODS["loop_response"],
                                       Basis("independent", 4, continuation="zero"), depth=2)
    assert len(factors) == 2
    for step, (down, up) in enumerate(factors, 1):
        torch.testing.assert_close(F.linear(x, shared) + F.linear(F.linear(x, down), up), x + adapter(x, step))


@pytest.mark.parametrize("method", ["loop_response", "loop_response_tied_diagonal"])
def test_train_calibrate_restore_and_evaluate_all_toy_stages(tmp_path, method):
    from looplora.run import Config, run

    order = ["C-STANCE", "FOMC", "NumGLUE-cm"]
    for index, task in enumerate(order, 1):
        directory = tmp_path / task
        directory.mkdir()
        for split in ("train", "calibration", "test"):
            record = {"id": f"{task}-{split}", "prompt": "question", "target": str(index)}
            (directory / f"{split}.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"orders": {"order1": order}}), encoding="utf-8")
    directory = tmp_path / "run"
    config = Config(str(manifest), str(directory), "order1", model="toy", method=method,
                    continuation="zero", device="cpu", dtype="float32", full_task_grid=True,
                    keep_stages=True, rank=2, max_new_tokens=1, max_length=24,
                    response_sketch_width=4, auxiliary_depth_weight=.2, micro_batch=1, effective_batch=1)
    result = run(config)
    assert set(result["steps"]) == {"1", "2", "3"}
    for index in range(4):
        for depth in ("2", "4"):
            assert set(result["scores"][str(index)][depth]) == set(order)
    assert len(result["steps"]["3"]["response"]["joint_kl"]) == 2
    final = torch.load(directory / "stage-3.pt", map_location="cpu", weights_only=True)
    for entry in final["bank"].values():
        part_state = entry["all"]
        assert len(part_state["history"]) == len(part_state["branches"]) == 3
        assert part_state["branches"][0]["coefficients"].shape == (1 if "tied" in method else 4, 2)

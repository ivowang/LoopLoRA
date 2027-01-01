import pytest

from .costs import budget, verify_groups, eval_summary


def test_training_budget():
    row = dict(arm="seq-sft", completed=192, tokens=883929, inputs=1306363)
    assert budget(row) == (2304, 2304, 424738)
    assert budget(dict(arm="warm", completed=96, tokens=442585, inputs=653222)) == (1152, 1152, 211789)
    assert budget(dict(arm="mixed-rl", completed=192, tokens=4000000, inputs=7379472)) == (
        2304,
        18432,
        3397904,
    )
    with pytest.raises(ValueError):
        budget(dict(row, completed=191))
    with pytest.raises(ValueError):
        budget(dict(row, inputs=1306362))


def test_verify_recounted_groups():
    rows = [
        dict(
            arm="seq-rl",
            domain=k,
            window="all",
            prompts=768,
            replies=6144,
            tokens=20000,
            correct=3072,
            truncated=100,
            empty=0,
            malformed=21,
            variable=384,
            all_zero=192,
            all_one=192,
            variable_if_reject_cap=387,
            lost_variable=1,
            became_variable=4,
            capped_pass=5,
        )
        for k in ("math", "code", "if")
    ]
    training = dict(
        arm="seq-rl",
        tokens=60000,
        reward=0.5,
        mixed=0.5,
        all_right=0.25,
        all_wrong=0.25,
        truncation=100 / 6144,
        empty=0,
        malformed=21 / 6144,
    )
    verify_groups(rows, training)
    with pytest.raises(ValueError):
        verify_groups(rows, dict(training, all_right=0.24))
    rows[0]["variable_if_reject_cap"] = 380
    with pytest.raises(ValueError):
        verify_groups(rows, training)


def test_modes():
    a = dict(mode="dev", n="288", tokens="500", prompt_tokens="88", generate_s="100", judge_s="0.5")
    v = eval_summary([a, a, dict(a, mode="sample")])
    assert v["dev"]["n"] == 576 and v["dev"]["tokens"] == 1000
    assert v["dev"]["panels"] == 2 and v["sample"]["judge_s"] == 0.5


def test_cost_page_needs_all_evidence():
    from .costs import page

    with pytest.raises(ValueError):
        page([], [], [], [], [])


def test_repeat_counts_and_runtime():
    from .costs import repeated
    from .replication import expected

    rows = [
        dict(
            point=p,
            depth=d,
            mode=m,
            suite=k,
            n=297 if k.startswith("arc") else 96,
            tokens=100,
            generate_s=1.5,
            judge_s=0.5,
            tokens_changed=0,
            stops_changed=0,
            scores_changed=0,
            statuses_changed=0,
            gained=0,
            lost=0,
        )
        for p, d, m, k in sorted(expected())
    ]
    text = repeated(rows)
    assert "7,605" in text and "5,200" in text and "78.0" in text and "26.0" in text
    assert "串行 GRPO | 1,755 | 0 | 0 | 0 | 0 |" in text
    with pytest.raises(ValueError):
        repeated(rows[:-1])
    with pytest.raises(ValueError):
        repeated(rows[:-1] + [rows[0]])
    rows[0]["scores_changed"] = 1
    with pytest.raises(ValueError):
        repeated(rows)
    rows[0].update(gained=1, statuses_changed=1)
    assert "混合 GRPO | 1,755 | 0 | 0 | 1 | 1 |" in repeated(rows)


def test_stage_costs_are_measured_in_equal_update_windows():
    from .costs import by_window

    rows = []
    for i in range(192):
        counts = {k: int(i // 64 == j) * 12 for j, k in enumerate(("math", "code", "if"))}
        rows.append(dict(arm="seq-rl", step=i + 1, tokens=10, inputs=30, step_s=2, **counts))
    total = dict(arm="seq-rl", tokens=1920, inputs=5760, active_s=384)
    windows = by_window(rows, total)
    assert len(windows) == 3
    assert windows[0] == (64, (768, 0, 0), 640, 1920, 128)
    assert windows[-1] == (192, (0, 0, 768), 640, 1920, 128)
    with pytest.raises(ValueError):
        by_window(rows, dict(total, active_s=382))
    with pytest.raises(ValueError):
        by_window(rows[:-1], total)
    rows[0]["math"] = 6
    with pytest.raises(ValueError):
        by_window(rows, total)

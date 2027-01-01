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
        page([],[],[],[],[])

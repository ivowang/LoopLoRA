import pytest

from .rollouts import condense, stats, compare, reconstruct, schedule_check


def replies(uid, passed, capped=0):
    return [
        dict(
            uid=uid,
            sample=j,
            end="length" if j < capped else "stop",
            ids=[7, 0],
            status="pass" if j < passed else "wrong",
            score=j < passed,
            empty=False,
        )
        for j in range(8)
    ]


def test_reconstruct():
    out = replies("a", 1, 1) + replies("b", 0) + replies("c", 8, 2)
    params = dict(
        prompts=["a", "b", "c"],
        step=11,
        tokens=48,
        reward=9 / 24,
        truncation=3 / 24,
        malformed=0,
        empty=0,
        mixed=1 / 3,
        all_wrong=1 / 3,
        all_right=1 / 3,
        domains={"if": dict(reward=9 / 24, mixed=1 / 3, all_wrong=1 / 3, all_right=1 / 3)},
    )
    groups = reconstruct(params, out, dict.fromkeys(("a", "b", "c"), "if"))
    s = stats(groups)
    assert s["prompts"] == 3 and s["replies"] == 24 and s["tokens"] == 48
    assert s["variable"] == 1 and s["variable_if_reject_cap"] == 1
    assert s["lost_variable"] == 1 and s["became_variable"] == 1
    assert s["correct"] == 9 and s["capped_pass"] == 3
    assert s["mean_reward"] == 9 / 24
    assert s["mean_reward_if_reject_cap"] == 6 / 24
    assert s["first_step"] == s["last_step"] == 11
    with pytest.raises(ValueError):
        reconstruct(dict(params, reward=0), out, dict.fromkeys(("a", "b", "c"), "if"))
    with pytest.raises(ValueError):
        reconstruct(params, out[:-1], dict.fromkeys(("a", "b", "c"), "if"))
    with pytest.raises(ValueError):
        reconstruct(params, out, dict.fromkeys(("a", "b", "c"), "math"))
    with pytest.raises(ValueError):
        condense("a", "math", 1, out[1:9])


def test_matched():
    a = [condense(u, "math", 22, replies(u, n)) for u, n in zip(("a", "b"), (8, 0))]
    b = [condense(u, "math", 30, replies(u, n)) for u, n in zip(("a", "b"), (3, 1))]
    s = compare(a, b)
    assert s["seq_first"] == 22 and s["mixed_last"] == 30
    assert s["mean_reward_diff"] == 0.25
    assert s["seq_only_variable"] == 0 and s["mixed_only_variable"] == 2
    assert s["better_seq"] == 1 and s["better_mixed"] == 1
    with pytest.raises(ValueError):
        compare(a, b[::-1])


def test_schedule():
    domain = dict(a="math", b="if", c="code", d="math")
    a = [dict(prompts=["a", "d"]), dict(prompts=["c", "b"])]
    b = [dict(prompts=["a", "b"]), dict(prompts=["d", "c"])]
    schedule_check([a, b], domain)
    with pytest.raises(ValueError):
        schedule_check([a, b[::-1]], domain)
    with pytest.raises(ValueError):
        schedule_check([a, b[0:1]], domain)


def test_exposure_ranges_align_with_the_mixed_windows():
    from .rollouts import exposure_ranges

    spans = exposure_ranges()
    assert spans[0] == ("all", 0, 768)
    assert ("t1", 0, 256) in spans and ("t3", 512, 768) in spans
    for prefix in ("t", "q"):
        assert [
            i for name, lo, hi in spans if name.startswith(prefix) for i in range(lo, hi)
        ] == list(range(768))

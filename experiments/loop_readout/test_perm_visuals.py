import pytest

pytest.importorskip("matplotlib")
from .perm_visuals import prepare_data, visual
from .figures import keyset
from .permutation_effects import AXES


def synthetic(group):
    levels = []
    pairs = []
    for obj in ("sft", "rl"):
        shifts = ("MCI",) if group == "pilot" else ("MCI", "RR")
        for k, arm in enumerate((*shifts, "MIX")):
            for key in keyset(group, obj, arm):
                for d in range(1, 5):
                    r = dict(key=key, loop=str(d))
                    for field in ("raw", "global", "foreign", "local", "aligned"):
                        r[field] = 35 + k
                    levels.append(r)
        for j, arm in enumerate(shifts):
            k = j - len(shifts)
            for d in range(1, 5):
                for seed in (
                    ("101",) if group == "pilot" else ("mean", "211", "307", "401")
                ):
                    v = dict(objective=obj, order=arm, seed=seed, loop=str(d))
                    for field in ("raw", "global", "foreign", "local", "aligned"):
                        v[field] = k
                        if field != "foreign":
                            v[field + "_lo"] = k - 1
                            v[field + "_hi"] = k + 1
                    for field in AXES:
                        v[field] = k / 4
                    pairs.append(v)
    return levels, pairs


@pytest.mark.parametrize("group", ["pilot", "main"])
def test_render_and_sign_checks(group):
    levels, pairs = synthetic(group)
    scores = prepare_data(group, levels, pairs)
    for v in visual(group, scores).values():
        assert v.startswith(b"\x89PNG")
    pairs[0]["offset"] += 1
    with pytest.raises(ValueError):
        prepare_data(group, levels, pairs)

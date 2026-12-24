from dataclasses import replace
from pathlib import Path

import pytest

from experiments.shared_loop.protocol import (ARMS, CORE, check_data, order, recipe, reference,
                                              spec, treatment, verify_budget)


def test_recipe_and_baseline_are_budget_matched():
    assert len(CORE) == 4 and CORE[0] == "lag-sd-lora"
    steps = generations = 0
    for model in ("ouro", "inkling"):
        for bench in ("trace", "crg"):
            common = set()
            for arm in CORE:
                cfg = recipe(model, bench, arm)
                assert Path(cfg.run_dir).parts[-3:] == (model, bench, arm)
                scheme = spec(cfg, bench, arm)
                assert scheme["kind"] == "lag" and scheme["mode"] == "joint" and scheme["strength"] == 1
                assert (scheme["qv"] is None) == (arm == "lag")
                assert cfg.auxiliary_depth_weight == 0 and cfg.rank == 8 and cfg.seed == 11
                if arm == "lag-sd-lora":
                    assert (cfg.method, cfg.learning_rate, cfg.sd_amplitude_lr) == ("sd_lora", .001, .008)
                data, record = reference(model, bench, cfg.method)
                common.add(tuple(order(cfg, bench)))
                steps += sum(x["updates"] for x in record["training"].values())
                generations += sum(x["count"] for x in data["samples"].values()) * len(data["order"])
                # Storing a wrong token budget or accidentally reusing another method must fail.
                with pytest.raises(ValueError):
                    verify_budget(cfg, bench, arm, 1, record["training"]["1"] | {"tokens": -1})
                dev = recipe(model, bench, arm, dev=True)
                assert len(order(dev, bench)) == 3 and dev.eval_split == "dev" and dev.run_dir != cfg.run_dir
            assert len(common) == 1
    assert (steps, generations) == (41760, 818816)


def test_modes_and_auxiliary_controls():
    assert len(set(ARMS)) == len(ARMS)
    assert treatment("single").kind == "single"
    assert treatment("protect-sd-lora").host == "sd_lora"
    assert treatment("now2-block-inflora").mode == "block"
    assert treatment("lag-free-lora").mode == "free"
    with pytest.raises(ValueError):
        treatment("lag-unknown")



def test_anonymous_and_native_collisions_do_not_leak():
    from experiments.shared_loop.panel import partition
    def pair(a, b):
        return [a, b]
    first = {"t": {"ok": pair("x", "x"), "ok2": pair("z", "z"), "a": pair("a", "b"),
                   "b": pair("b", "c"), "c": pair("keep", "bad"), "d": pair("p", "q")}}
    other = {"t": {key: pair(key, key) for key in first["t"]}}
    other["t"]["d"] = pair("also-bad", "d")
    result = partition([first, other], [set(["bad"]), set(["also-bad"])])
    task = result["t"]
    assert set(task["tune"] + task["audit"]) == {"ok", "ok2"}
    assert len(task["audit"]) == len(task["tune"]) == 1
    assert task["excluded"] == 4

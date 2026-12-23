from pathlib import Path

import pytest
import torch

from experiments.working_memory.trained_probe import compare, prefix_batch, requests, summarize


def test_second_readout_uses_vllm_prefix_even_if_argmax_differs():
    batch, mask = prefix_batch([5, 3, 2], [4, 7], 0, "cpu")
    assert batch.ids.tolist() == [[5, 3, 2, 4]]
    assert mask.tolist() == [[False, False, True, True]]
    logits = torch.zeros(2, 15)
    logits[0, 5], logits[0, 4], logits[1, 7] = 5., 4.9, 2.
    record = compare(logits, [4, 7])
    assert record["gaps"] == pytest.approx([.1, 0.])
    stats = summarize([record])
    assert stats["first"] == 0 and stats["second"] == 1
    assert stats["first_top10"] == stats["second_top10"] == stats["requests"] == 1
    with pytest.raises(ValueError):
        compare(logits, [4])
    with pytest.raises(ValueError):
        summarize([record | {"tokens": [4]}])


@pytest.mark.parametrize("model", ["ouro", "inkling"])
@pytest.mark.parametrize("bench", ["trace", "crg"])
def test_all_arms_share_the_same_development_prompt_identifiers(model, bench):
    from experiments.working_memory.protocol import recipe
    arms = [recipe(model, bench, a) for a in ("wm", "wm-lora", "wm-inflora")]
    if not Path(arms[0].manifest).is_file():
        pytest.skip("Development data unavailable.")
    samples = [requests(cfg, bench) for cfg in arms]
    assert len(samples[0]) == (32 if bench == "trace" else 40)
    assert samples[0] == samples[1] == samples[2]
    assert len(set((task, row["id"]) for task, row in samples[0])) == len(samples[0])


def test_tied_logits_use_first_argmax_then_stable_class_order():
    scores = torch.ones(2, 18, dtype=torch.bfloat16)
    record = compare(scores, [0, 1])
    assert record["top"] == [list(range(10))]*2
    assert record["gaps"] == [0., 0.]
    assert summarize([record])["second"] == 0


def test_must_route_both_decisions_and_each_boundary_once():
    from experiments.working_memory.trained_probe import check_route
    route = {"active_tokens": 4, "reached": 2, "requests": 2, "scheduled_tokens": 13, "boundaries": [1, 1]}
    check_route(route, 2, 11)
    for k in ("active_tokens", "reached", "requests", "scheduled_tokens"):
        with pytest.raises(ValueError):
            check_route(route | {k: route[k]-1}, 2, 11)
    with pytest.raises(ValueError):
        check_route(route | {"boundaries": [0, 2]}, 2, 11)


def test_published_deployment_probe_matches_every_final_checkpoint_and_token():
    from collections import Counter
    from experiments.working_memory.archive import REPORT
    from experiments.working_memory.protocol import ARMS, BENCHES, MODELS, read, digest

    audit = read(REPORT / "trained-probe.json")
    ranks, ties = Counter(), 0
    assert len(audit) == 12
    for model in MODELS:
        for bench in BENCHES:
            keyfiles = set()
            for arm in ARMS:
                record = audit[f"{model}/{bench}/{arm}"]
                native, dec = record["native"], record["vllm"]
                cfg = read(REPORT / f"{model}-{bench}" / f"{arm}.json")
                checkpoint = cfg["stages"][str(len(cfg["order"]))]["weight_sha256"]
                binding = native["binding"]
                assert binding == dec["binding"] and binding["arm"] == arm
                assert binding["checkpoint"] == checkpoint
                keyfiles.add(binding["input"]["sha256"])
                assert digest(dec) == native["decode_sha256"]
                assert dec["tokens"] == [r["tokens"] for r in native["records"]]
                assert native["summary"] == summarize(native["records"])
                assert dec["route"]["boundaries"] == [1] * (4 * len(cfg["order"]))
                for row in native["records"]:
                    for chosen, top, gap in zip(row["tokens"], row["top"], row["gaps"], strict=True):
                        ranks[top.index(chosen) + 1] += 1
                        ties += int(chosen != top[0] and gap == 0)
            assert len(keyfiles) == 1
    assert ranks == {1: 840, 2: 20, 3: 4} and ties == 3

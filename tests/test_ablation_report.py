from importlib import import_module
import json

import pytest


REPORT = import_module("experiments.trace-crg-fisher234-rank8-ablation-seed11.report")


def test_generation_cost_aggregates_formal_stage_logs(tmp_path):
    paths = []
    for stage, seconds in ((1, 1.5), (2, 2.5)):
        path = tmp_path / f"evaluate-{stage}-{stage}-depth-4.log"
        events = [
            {"event": "vllm_generation", "task": "first", "depth": 4, "requests": 3,
             "prompt_tokens": 11, "generated_tokens": 7, "seconds": seconds},
            {"event": "vllm_generation", "task": "second", "depth": 4, "requests": 2,
             "prompt_tokens": 8, "generated_tokens": 4, "seconds": seconds},
        ]
        path.write_text("\n".join(json.dumps(event) for event in events))
        paths.append(path)
    row = {"first": {"count": 3}, "second": {"count": 2}}

    result = REPORT.generation_cost(tmp_path, {"1": row, "2": row})

    assert result == {"requests": 10, "prompt_tokens": 38, "generated_tokens": 22, "seconds": 8.0,
                      "logs": {path.name: REPORT.dataset_hash(path) for path in paths}}
    with pytest.raises(ValueError, match="generation"):
        REPORT.generation_cost(tmp_path, {"1": row | {"second": {"count": 5}}})

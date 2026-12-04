import json

from looplora.run import Config, run


def test_sd_lora_runs_and_resumes_via_cli_protocol(tmp_path):
    rows = ({"id": "a", "prompt": "question", "target": "yes"},
            {"id": "b", "prompt": "different", "target": "no"})
    order = ("C-STANCE", "FOMC")
    for task in order:
        (tmp_path / task).mkdir()
        for split in ("train", "test"):
            records = [{**row, "id": f'{task}-{split}-{row["id"]}'} for row in rows]
            (tmp_path / task / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"orders": {"order1": order}}), encoding="utf-8")
    output = tmp_path / "run"
    config = Config(manifest=str(manifest), run_dir=str(output), order="order1", model="toy",
                    method="sd_lora", train_depth=2, depths=(2,), primary_depths=(2,), rank=2,
                    max_length=24, max_new_tokens=2, micro_batch=2, effective_batch=2,
                    device="cpu", dtype="float32")
    results = run(config)
    assert set(results["scores"]) == {"0", "1", "2"}
    assert results["steps"]["2"]["trainable_parameters"] > 0
    (output / "results.json").unlink()
    assert run(config)["scores"] == results["scores"]

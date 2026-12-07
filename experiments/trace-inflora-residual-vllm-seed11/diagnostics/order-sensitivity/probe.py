"""Replay NumGLUE-cm at depth four and intervene on saved loop corrections."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import torch

from looplora.run import (
    Config, EVAL_TOKENS, dataset_hash, evaluation_records, measured_score, source_hash,
    verify_split_hash, write_json,
)
from looplora.training import prompt_ids
from looplora.vllm_backend import VLLMBackend, VLLM_VERSION


BUNDLE = Path(__file__).resolve().parents[2]
TASK = "NumGLUE-cm"
DEPTH = 4
METHODS = ("inflora", "inflora_residual")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_bank(entry, stage):
    item = entry["checkpoints"][str(stage)]
    path = Path(entry["checkpoint_directory"]) / item["file"]
    if dataset_hash(path) != item["sha256"]:
        raise ValueError(f"Unexpected checkpoint digest in {path}.")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state["done"] != stage:
        raise ValueError(f"Unexpected training stage in {path}.")
    return state["bank"]


def task_slots(before, after):
    slots = {}
    for name, layer in after.items():
        previous = len(before[name]["updates"])
        added = len(layer["updates"]) - previous
        if added not in (0, 1):
            raise ValueError(f"Expected one stage of checkpoint growth in {name}.")
        slots[name] = previous if added else None
    return slots


def ablate(bank, slots, *, own, others):
    def mask(branch, enabled):
        if branch is None or enabled:
            return branch
        left, right, coefficients = branch
        return left, right, torch.zeros_like(coefficients)

    return {
        name: layer | {"residuals": [
            mask(branch, own if index == slots[name] else others)
            for index, branch in enumerate(layer["residuals"])
        ]}
        for name, layer in bank.items()
    }


class Panel:
    def __init__(self, backend, rows, maximum):
        self.rows = rows
        self.maximum = maximum
        tokenizer = backend.tokenizer
        self.inputs = [prompt_ids(tokenizer, row["prompt"], backend.config.max_length - maximum) for row in rows]
        self.targets = [tokenizer.encode(row["target"], add_special_tokens=False) for row in rows]
        if any(not target or len(target) >= maximum for target in self.targets):
            raise ValueError("Expected each reference answer to fit in the generation budget.")

    def measure(self, backend):
        tokenizer = backend.tokenizer
        sequences = backend.generate_tokens(self.inputs, self.maximum)
        predictions = [tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                       for ids in sequences]
        scored = measured_score(TASK, self.rows, predictions)
        correct_ids = [row["id"] for row, prediction in zip(self.rows, predictions, strict=True)
                       if prediction == row["target"]]
        loose = sum(prediction.strip().casefold() == row["target"].strip().casefold()
                    for row, prediction in zip(self.rows, predictions, strict=True))
        if not math.isclose(scored["score"], len(correct_ids) / len(self.rows)):
            raise RuntimeError("NumGLUE-cm scorer and replay accuracy disagree.")
        forced = [prompt + target for prompt, target in zip(self.inputs, self.targets, strict=True)]
        params = backend.sampling_params(temperature=0., max_tokens=1, detokenize=False, prompt_logprobs=1)
        outputs = backend.engine.generate([{"prompt_token_ids": ids} for ids in forced], params, use_tqdm=False)
        nll = 0.
        tokens = 0
        for ids, target, output in zip(forced, self.targets, outputs, strict=True):
            if output.prompt_token_ids != ids:
                raise RuntimeError("Expected unchanged prompt IDs in teacher-forced scoring.")
            positions = output.prompt_logprobs[-len(target):]
            nll -= sum(entry[token].logprob for token, entry in zip(target, positions, strict=True))
            tokens += len(target)
        return scored | {"correct_ids": correct_ids, "loose_match_count": loose,
                         "answer_nll": nll / tokens, "answer_tokens": tokens}


def run(order, method, *, first_task_shared_control=False):
    index = read_json(BUNDLE / "artifacts.json")
    entry = index["runs"][order][method]
    directory = BUNDLE / entry["reference_dir"]
    for filename in ("config", "results"):
        if dataset_hash(directory / f"{filename}.json") != entry[f"{filename}_sha256"]:
            raise ValueError(f"Unexpected {filename} digest for {order}/{method}.")
    config = Config(**read_json(directory / "config.json"))
    saved = read_json(directory / "results.json")
    if (config.order != order or config.method != method or config.eval_backend != "vllm"
            or config.train_depth != DEPTH or config.eval_split != "test"):
        raise ValueError("The probe requires the archived four-loop vLLM protocol.")
    manifest = Path(config.manifest)
    if dataset_hash(manifest) != index["manifest_sha256"]:
        raise ValueError("Unexpected TRACE manifest.")
    manifest_data = read_json(manifest)
    for split in ("test", "dev"):
        verify_split_hash(manifest, manifest_data, TASK, split)
    order_list = saved["meta"]["order"]
    acquired, final = 1 + order_list.index(TASK), len(order_list)
    if first_task_shared_control and (method != "inflora" or acquired != 1):
        raise ValueError("Use order2 and inflora for the first-task shared readout comparison.")
    before_stage = acquired - 1
    after = load_bank(entry, acquired)
    frozen = {name: {"updates": [], "subspace": None, "residuals": []} for name in after}
    before = load_bank(entry, before_stage) if before_stage else frozen
    slots = task_slots(before, after)
    backend = VLLMBackend(config, DEPTH, tasks=final)
    maximum = config.max_new_tokens or EVAL_TOKENS[TASK]
    panels = {"test": Panel(backend, evaluation_records(config, manifest, TASK, DEPTH), maximum),
              "dev": Panel(backend, evaluation_records(
                  replace(config, eval_split="dev", exclude_test_prompt_duplicates=True),
                  manifest, TASK, DEPTH), maximum)}
    result = {"order": order, "method": method, "task_order": order_list, "task": TASK, "depth": DEPTH,
              "source_sha256": source_hash(), "engine_version": VLLM_VERSION, "task_stage": acquired,
              "manifest_sha256": index["manifest_sha256"],
              "checkpoint_sha256": {stage: item["sha256"] for stage, item in entry["checkpoints"].items()},
              "ids": {split: [row["id"] for row in panel.rows] for split, panel in panels.items()}, "stages": {}}
    stages = (acquired,) if first_task_shared_control else range(before_stage, final + 1)
    for stage in stages:
        bank = (before if stage == before_stage else after if stage == acquired else load_bank(entry, stage))
        arms = {"full": bank}
        if first_task_shared_control:
            residual_entry = index["runs"][order]["inflora_residual"]
            residual_bank = load_bank(residual_entry, stage)
            if any(len(layer["updates"]) != 1 or len(residual_bank[name]["updates"]) != 1
                   or not torch.equal(layer["updates"][0][0], residual_bank[name]["updates"][0][0])
                   for name, layer in bank.items()):
                raise ValueError("The shared readout comparison requires identical first-task input bases.")
            # Both shared updates are read through the static Ouro engine.
            arms["ours_native_shared"] = {
                name: {key: layer[key] for key in ("updates", "subspace")}
                for name, layer in residual_bank.items()
            }
            result["ours_native_shared_checkpoint_sha256"] = residual_entry["checkpoints"]["1"]["sha256"]
        if method == "inflora_residual" and stage:
            if stage == before_stage:
                arms["no_residual"] = ablate(bank, slots, own=False, others=False)
            elif stage in (acquired, final):
                arms.update(
                    no_residual=ablate(bank, slots, own=False, others=False),
                    own_only=ablate(bank, slots, own=True, others=False),
                    other_only=ablate(bank, slots, own=False, others=True),
                )
        metrics = result["stages"][str(stage)] = {}
        for name, state in arms.items():
            backend.restore(state)
            metrics[name] = {split: panel.measure(backend) for split, panel in panels.items()}
            published = saved["scores"][str(stage)].get(str(DEPTH), {}).get(TASK)
            if published is not None and name == "full":
                test = metrics[name]["test"]
                if (test["ids_sha256"], test["count"]) != (published["ids_sha256"], published["count"]):
                    raise ValueError("The replay changed the test sample identities.")
                metrics[name]["official_score_difference"] = test["score"] - published["score"]
            print(json.dumps({"order": order, "stage": stage, "method": method, "condition": name,
                              **{split: [point["score"], point["answer_nll"]]
                                 for split, point in metrics[name].items() if split in panels}}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", choices=("order1", "order2"), required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-task-shared-control", action="store_true",
                        help="Replay the two first-task shared updates through one native static Ouro engine.")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, run(args.order, args.method, first_task_shared_control=args.first_task_shared_control))


if __name__ == "__main__":
    main()

"""Read-only, first-task diagnostics for the Ouro InfLoRA optimization gap."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import fmean
import sys

import torch
from torch.nn import functional as F

from looplora.inflora_study import _bank, _dev_items, _factor_norm, _readouts
from looplora.reproduce import saved_settings
from looplora.run import (
    Config, dataset_hash, encode_split, evaluate, source_hash, verify_split_hash, write_json,
)
from looplora.training import microbatches, pack_examples, train_stage


EXPERIMENTS = Path("experiments")
ROUTING = EXPERIMENTS / "trace-learned-routing-seed11"


def read(path):
    return json.loads(path.read_bytes())


def load_arms(order):
    old = EXPERIMENTS / f"trace-{order}-seed11"
    configs = {"static": Config(**read(old / "configs/inflora.json")),
               "shared": Config(**read(ROUTING / "configs" / f"{order}-shared.json"))}
    expected = {"static": read(old / "artifacts.json")["methods"]["inflora"]["stages"]["1"]["sha256"],
                "shared": read(ROUTING / "artifacts.json")["runs"][order]["shared"]["stages"]["1"]["sha256"]}
    states = {}
    for mode, config in configs.items():
        path = Path(config.run_dir) / "stage-1.pt"
        assert dataset_hash(path) == expected[mode]
        state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        assert state["done"] == 1 and state["config"] == saved_settings(config)
        states[mode] = state
    assert states["static"]["evaluation"] == states["shared"]["evaluation"]
    assert states["static"]["bank"].keys() == states["shared"]["bank"].keys()
    manifest = Path(configs["static"].manifest)
    data = read(manifest)
    task = data["orders"][order][0]
    for split in ("dev", "test", "train"):
        verify_split_hash(manifest, data, task, split)
    return configs, states, expected, manifest, task


def dev_config(config):
    return replace(config, eval_split="dev", eval_cap=256, panel_cap=0, primary_depths=(2, 4),
                   exclude_test_prompt_duplicates=True)


@torch.inference_mode()
def measure(bank, config, task):
    bank.set_folded(True)
    items = _dev_items(config, bank.backend, task)
    rows = []
    cursor = 0
    try:
        for subset in microbatches([item[2] for item in items], config.calibration_batch,
                                   config.microbatch_tokens):
            counts = [len(x.target_ids) for x in subset]
            batch = pack_examples(subset, bank.backend.tokenizer.pad_token_id, config.device)
            logits, gold = _readouts(bank.backend, batch, config.depths)
            nll = {
                str(d): [float(chunk.sum()) for chunk in
                         F.cross_entropy(logits[d].float(), gold, reduction="none").split(counts)]
                for d in config.depths
            }
            for i, count in enumerate(counts):
                row, group, _ = items[cursor+i]
                rows.append({"id": row, "group": group, "tokens": count,
                             "nll": {d: values[i] for d, values in nll.items()}})
            cursor += len(subset)
    finally:
        bank.set_folded(False)
    generated = evaluate(bank, config, Path(config.manifest), {d: [task] for d in config.depths})
    total = sum(row["tokens"] for row in rows)
    summary = {str(d): {"nll": sum(row["nll"][str(d)] for row in rows) / total,
                         "score": generated[str(d)][task]["score"]}
               for d in config.depths}
    return {"summary": summary, "scores": generated, "rows": rows}


def shared_factors(layer):
    part = layer["all"]
    branch, = part["branches"]
    f = branch["factors"]
    assert part["routing"] == "shared" and branch["spectral"] and not part["active"]
    return f["a"], f["b"] * (f["sigma"] / 2)


def as_dense_branch(part, a, b):
    return {"updates": [(a, b)], "subspace": part.get("subspace")}


def replace_shared_factors(layer, factors):
    part = layer["all"]
    branch, = part["branches"]
    return {"all": part | {"branches": [branch | {"factors": factors}]}}


def inference(order, output):
    cfg, states, hashes, manifest, task = load_arms(order)
    static, shared = states["static"]["bank"], states["shared"]["bank"]
    norms, casts = [], []
    static_spectral, shared_scaled, static_scaled, shared_merged = {}, {}, {}, {}
    for name in static:
        (a, b), = static[name]["updates"]
        s_a, s_b = shared_factors(shared[name])
        spectral = shared[name]["all"]["branches"][0]["factors"]
        u, singular, r_t = torch.linalg.svd(b.double(), full_matrices=False)
        u, singular, r_t = u.float(), singular.float(), r_t.float()
        rotated_a = r_t @ a
        n_static = float(_factor_norm((a,b)))
        n_shared = float(_factor_norm((s_a,s_b)))
        scale = n_static / n_shared
        projected = r_t.T @ (rotated_a.double() @ a.double().T).float()
        assert (projected - torch.eye(a.shape[0])).abs().max() < 1e-5
        assert float((b - (u * singular) @ r_t).norm() / b.norm()) < 1e-6
        from_static = {"a": rotated_a, "b": u, "sigma": 2*singular}
        from_shared = spectral | {"sigma": spectral["sigma"] * scale}
        shrink_static = from_static | {"sigma": (2*singular)/scale}
        static_spectral[name] = replace_shared_factors(shared[name], from_static)
        shared_scaled[name] = replace_shared_factors(shared[name], from_shared)
        static_scaled[name] = replace_shared_factors(shared[name], shrink_static)
        shared_merged[name] = as_dense_branch(static[name], s_a, s_b)
        cast_norm = lambda aa, bb: float(_factor_norm((aa.bfloat16(), bb.bfloat16())))
        casts.append(abs(cast_norm(rotated_a, u*singular) - cast_norm(s_a,s_b*scale)) / n_static)
        norms.append((n_static, n_shared))
    results = {}
    for mode, bank_states in (
        ("static", (("static_native", static), ("shared_dense_merge", shared_merged))),
        ("shared", (("static_spectral_execution", static_spectral), ("shared_native", shared),
                    ("shared_scaled_to_static", shared_scaled), ("static_scaled_to_shared", static_scaled))),
    ):
        bank = _bank(cfg[mode])
        for label, payload in bank_states:
            bank.restore(payload)
            results[label] = measure(bank, dev_config(cfg[mode]), task)
            print(order,label,results[label]["summary"],flush=True)
        del bank
        torch.cuda.empty_cache()
    assert all([(x["id"],x["tokens"]) for x in arm["rows"]] ==
               [(x["id"],x["tokens"]) for x in results["static_native"]["rows"]]
               for arm in results.values())
    payload = {"order": order, "task": task, "stage_sha256": hashes, "source_sha256": source_hash(),
               "script_sha256": dataset_hash(Path(__file__)), "manifest_sha256": dataset_hash(manifest),
               "norm_ratio_shared_to_static": fmean(b/a for a,b in norms),
               "max_relative_bf16_norm_match_error": max(casts), "arms": results}
    write_json(output,payload)


def optimization(order, output):
    cfg, states, hashes, manifest, task = load_arms(order)
    warm = states["shared"]["steps"]["1"]["spectral"]["warmup_updates"]
    seed = cfg["static"].seed*1009+1
    original = torch.optim.AdamW
    results, warm_updates = {}, {}
    for label, mode, reset in (("static_replay", "static", False), ("static_reset", "static", True),
                                ("spectral_replay", "shared", False)):
        config = cfg[mode]
        torch.manual_seed(seed)
        bank = _bank(config, calibrate=True)
        train = encode_split(bank.backend,manifest,task,"train",config.train_cap,config.max_length)
        for name, layer in bank.layers.items():
            (directions, _), = states["static"]["bank"][name]["updates"]
            if mode == "static":
                layer.start_task(directions)
            else:
                layer.start_task(config.rank, directions=directions)
        updates = 0

        class AuditedAdamW(original):
            def step(self, closure=None):
                nonlocal updates
                if reset and updates == warm:
                    self.state.clear()
                result = super().step(closure)
                updates += 1
                if updates == warm:
                    warm_updates[label] = {
                        name: (layer.output_factor if mode == "static"
                               else layer.parts["all"].active.b).detach().cpu().clone()
                        for name, layer in bank.layers.items()}
                return result

        torch.optim.AdamW = AuditedAdamW
        try:
            details = train_stage(bank, train, device=config.device, depth=config.train_depth, seed=seed,
                                  micro_batch=config.micro_batch, effective_batch=config.effective_batch,
                                  epochs=config.epochs, learning_rate=config.learning_rate, strength=config.strength,
                                  stage=1, auxiliary_depth_weight=config.auxiliary_depth_weight,
                                  spectral_warmup=config.spectral_warmup, spectral_ramp=config.spectral_ramp,
                                  spectral_sigma_lr_scale=config.spectral_sigma_lr_scale,
                                  microbatch_tokens=config.microbatch_tokens,
                                  spectral_gamma=config.spectral_gamma)
        finally:
            torch.optim.AdamW = original
        bank.finish_task()
        actual = bank.export()
        if mode == "static":
            folded = actual
        else:
            folded = {name: as_dense_branch(states["static"]["bank"][name], *shared_factors(layer))
                      for name, layer in actual.items()}
        residual = max(float((x-warm_updates["static_replay"][name]).abs().max())
                       for name,x in warm_updates[label].items())
        assert residual < 1e-6
        del bank
        torch.cuda.empty_cache()
        view = _bank(cfg["static"], {"bank": folded})
        metrics = measure(view, dev_config(cfg["static"]),task)
        del view
        torch.cuda.empty_cache()
        expected = states[mode]["steps"]["1"]
        for key in ("updates","tokens","padded_tokens"):
            assert details[key] == expected[key]
        data = {"training": details, "archive_train_ce": [expected["loss"],expected["auxiliary_loss"]],
                "warmup_b_max_abs_difference": residual, "evaluation": metrics}
        results[label] = data
        print(order,label,"training",details["loss"],details["auxiliary_loss"],
              "last epoch",details["epochs"][-1],"dev",metrics["summary"],flush=True)
        write_json(output, {"order":order,"task":task,"warmup_updates":warm,"stage_sha256":hashes,
                            "source_sha256":source_hash(),"script_sha256":dataset_hash(Path(__file__)),
                            "manifest_sha256":dataset_hash(manifest),"arms":results})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("inference","optimization"))
    ap.add_argument("order",choices=("order1","order2"))
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    (inference if args.mode=="inference" else optimization)(args.order,args.output)


if __name__=="__main__":
    main()

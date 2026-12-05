"""Shard a frozen-model evaluation by depth and merge comparable results."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from looplora.run import Config, configuration_recipe, dataset_hash, signature_for_evaluation, write_json


def combine_scores(protocol, parts):
    requested = set(protocol["depths"])
    collected = {}
    for result in parts:
        if result["meta"]["config"]["method"] != "frozen":
            raise ValueError("A frozen reference cannot contain trained scores.")
        actual = result["meta"]["evaluation"]
        local = set(actual["depths"])
        compatible = protocol | {"depths": actual["depths"], "primary_depths":
                                  [d for d in protocol["primary_depths"] if d in local]}
        if compatible != actual or not local.issubset(requested):
            raise ValueError("An incompatible evaluation protocol was used for a frozen result.")
        shard = result["scores"]["0"]
        if set(shard) != {str(d) for d in local} or collected.keys() & shard.keys():
            raise ValueError("Frozen evaluation shards must be disjoint and match their declared depth.")
        collected.update(shard)
    if collected.keys() != {str(d) for d in requested}:
        raise ValueError("Missing requested frozen evaluation depths.")
    return collected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "merge"))
    p.add_argument("--config", required=True, type=Path, help="Complete evaluation configuration.")
    p.add_argument("--queue", type=Path, help="Queue for individual depth configurations.")
    p.add_argument("--output", type=Path, help="Merged reference results file.")
    args = p.parse_args()
    base = Config(**json.loads(args.config.read_text(encoding="utf-8")))
    if base.method != "frozen":
        p.error("The reference configuration must have method=frozen.")
    base.validate()
    root = Path(base.run_dir)
    if args.action == "prepare":
        if not args.queue:
            p.error("Set --queue for prepare.")
        args.queue.mkdir(parents=True, exist_ok=True)
        for d in base.depths:
            shard = replace(base, run_dir=str(root / f"depth-{d}"), train_depth=d, depths=[d],
                            primary_depths=[d] if d in base.primary_depths else [])
            shard.validate()
            write_json(args.queue / f"depth-{d:03d}.json", configuration_recipe(shard))
    else:
        output = args.output or root / "results.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        parts = [json.loads((root / f"depth-{d}" / "results.json").read_text(encoding="utf-8"))
                 for d in base.depths]
        protocol = signature_for_evaluation(base, dataset_hash(Path(base.manifest)))
        result = {"meta": {"config": configuration_recipe(base), "evaluation": protocol,
                           "order": parts[0]["meta"]["order"], "source_shards": len(parts)},
                  "scores": {"0": combine_scores(protocol, parts)}, "steps": {}}
        write_json(output, result)
        print(output)


if __name__ == "__main__":
    main()

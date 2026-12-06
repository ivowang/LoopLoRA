"""Audit the six full runs and report results on aligned TRACE samples."""

import argparse
import json
from pathlib import Path

from looplora.deferred import matching_settings
from looplora.report import build_report, render_markdown
from looplora.reproduce import saved_settings
from looplora.run import Config, write_json


BUNDLE = Path(__file__).resolve().parent
EXPERIMENTS = BUNDLE.parent
ROUTES = ("shared", "gain", "learned")
BUDGET = ("updates", "tokens", "padded_tokens")
MODEL_ID = ("hf_snapshot_implementation_sha256", "hf_snapshot_weights_sha256")


def _read(path):
    return json.loads(path.read_bytes())


def _sample_identity(point):
    panel = point.get("panel")
    return point["count"], point["ids_sha256"], _sample_identity(panel) if panel else None


def audit_run(observed, reference):
    if any(observed["meta"][key] != reference["meta"][key] for key in ("evaluation", "order")):
        raise ValueError("Run order or evaluation signature differs from the official archive.")
    if any(observed["meta"]["evaluator"][key] != reference["meta"]["evaluator"][key] for key in MODEL_ID):
        raise ValueError("Ouro snapshot differs from the official archive.")
    order = reference["meta"]["order"]
    expected_steps = reference["steps"]
    actual_steps = observed["steps"]
    if (len(order) != 8 or actual_steps.keys() != expected_steps.keys()
            or any(actual_steps[stage][key] != step[key]
                   for stage, step in expected_steps.items() for key in ("task", *BUDGET))):
        raise ValueError("Observed training work differs from the eight-task archive.")

    def identities(scores):
        return {stage: {depth: {task: _sample_identity(point) for task, point in tasks.items()}
                        for depth, tasks in depths.items()} for stage, depths in scores.items()}

    scores = observed["scores"]
    if identities(scores) != identities(reference["scores"]):
        raise ValueError("Evaluation coverage or sample identity differs from the official archive.")
    last = scores[str(len(order))]
    paired_gaps = {}
    for task in order:
        shallow, deep = last["2"][task], last["4"][task]
        paired = deep.get("panel", deep)
        if _sample_identity(shallow) != _sample_identity(paired):
            raise ValueError(f"Cross-depth sample identity differs for {task}.")
        paired_gaps[task] = paired["score"] - shallow["score"]
    return {
        **{key: sum(step[key] for step in actual_steps.values()) for key in BUDGET},
        "scored_cells": {depth: sum(len(tasks[depth]) for stage, tasks in scores.items() if stage != "0")
                         for depth in ("2", "4")},
        "paired_depth_gain_by_task": paired_gaps,
    }


def report_runs(root):
    audits, paths, sources = {}, [], set()
    for order in ("order1", "order2"):
        hybrid = EXPERIMENTS / "trace-spectral-inflora-seed11" / "reference" / order / "results.json"
        reference = _read(hybrid)
        paths.append(hybrid)
        archived = EXPERIMENTS / f"trace-{order}-seed11" / "reference"
        paths.extend(archived / method / "results.json" for method in ("inflora", "looplora"))
        audits[order] = {}
        for route in ROUTES:
            config = Config(**_read(BUNDLE / "configs" / f"{order}-{route}.json"))
            path = root / order / route / "results.json"
            observed = _read(path)
            meta = observed["meta"]
            if not matching_settings(meta["config"], saved_settings(config)):
                raise ValueError(f"Run settings differ from the locked configuration in {path}.")
            if ("initial_source_sha256" in meta
                    or meta["evaluator"]["source_sha256"] != meta["source_sha256"]):
                raise ValueError(f"Mixed training or evaluation source versions in {path}.")
            sources.add((meta["git"], meta["source_sha256"]))
            audits[order][route] = audit_run(observed, reference)
            paths.append(path)
    if len(sources) != 1:
        raise ValueError("The six routing runs must use the same training revision.")
    manifest = EXPERIMENTS / "trace-order1-seed11" / "trace-manifest.json"
    summary = build_report(paths, scope="main", title="Learned spectral routing on TRACE",
                           expected_seeds=(11,), manifest=manifest,
                           comparisons=tuple(("spectral_inflora_learned", baseline)
                                             for baseline in ("spectral_inflora_shared", "spectral_inflora_gain",
                                                              "inflora")))
    summary["audits"] = audits
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Directory containing order1 and order2 outputs.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the JSON and Markdown reports.")
    args = parser.parse_args()
    summary = report_runs(args.runs)
    markdown = [render_markdown(summary), "## Final four-loop minus two-loop score on paired samples", ""]
    markdown.extend(["| Order | Routing | Task | Difference in points |", "| --- | --- | --- | ---: |"])
    for order, routes in summary["audits"].items():
        for route, audit in routes.items():
            for task, value in audit["paired_depth_gain_by_task"].items():
                markdown.append(f"| {order} | {route} | {task} | {100 * value:+.2f} |")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "summary.json", summary)
    (args.output / "summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

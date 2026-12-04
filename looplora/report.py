"""Summarize completed LoopLoRA runs and compare methods on matched seeds."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from glob import glob, has_magic
from hashlib import sha256
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean, NormalDist, stdev

from looplora.metrics import summarize_run


SCOPES = {"smoke": "Smoke check", "dev": "TRACE development", "main": "Held-out benchmark"}
TRAINING_BUDGET = ("train_cap", "calibration_cap", "epochs", "effective_batch")
METHOD_COLUMNS = (
    ("average", "Final"), ("immediate", "Immediate"), ("bwt", "BWT"), ("bwt_trace", "TRACE BWT"),
    ("acquisition", "Acquisition"), ("depth_gain", "Depth gain"), ("bwt_shift", "BWT shift"),
)
PAIR_COLUMNS = (
    ("average", "Δ final"), ("bwt", "Δ BWT"), ("acquisition", "Δ acquisition"), ("depth_gain", "Δ depth gain"),
)
# The 0.975 column of the NIST Student t critical values table, for 1–30 degrees of freedom.
# https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm
T_CRITICAL = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


@dataclass(frozen=True)
class Run:
    path: Path
    config: dict
    evaluation: dict
    order: tuple[str, ...]
    frozen: dict
    summary: dict


def _result_paths(patterns: list[str | Path]) -> tuple[list[Path], list[str], list[str]]:
    complete, incomplete, unmatched = set(), set(), set()
    for item in patterns:
        pattern = str(Path(item).expanduser())
        matches = [Path(path) for path in glob(pattern, recursive=True)]
        candidates = [path for path in matches if path.is_dir() or path.name == "results.json"]
        if not candidates and not has_magic(pattern) and not Path(pattern).exists():
            candidates = [Path(pattern)]
        if not candidates:
            unmatched.add(str(item))
        for candidate in candidates:
            path = (candidate if candidate.name == "results.json" else candidate / "results.json").resolve()
            if path.is_file():
                complete.add(path)
            else:
                incomplete.add(str(path))
    return sorted(complete), sorted(incomplete), sorted(unmatched)


def _measurement(record: dict) -> dict:
    score, count, ids = (record[key] for key in ("score", "count", "ids_sha256"))
    if not isfinite(score) or not 0 <= score <= 1 or count <= 0 or not ids:
        raise ValueError("Invalid score, evaluation count, or sample signature")
    return {"score": score, "count": count, "ids_sha256": ids}


def _score_record(record: dict) -> dict:
    point = _measurement(record)
    if "panel" in record:
        point["panel"] = _measurement(record["panel"])
    return point


def _read_run(path: Path) -> Run:
    try:
        result = json.loads(path.read_bytes())
        config = result["meta"]["config"]
        evaluation = result["meta"]["evaluation"]
        order = tuple(result["meta"]["order"])
        if not order or len(order) != len(set(order)):
            raise ValueError("Expected an ordered list of distinct tasks")
        if any(config[key] != value for key, value in evaluation.items() if key in config):
            raise ValueError("Evaluation signature disagrees with the run configuration")
        scores = {
            stage: {
                depth: {task: _score_record(record) for task, record in values.items()}
                for depth, values in depths.items()
            }
            for stage, depths in result["scores"].items()
        }
        frozen = {str(depth): {task: scores["0"][str(depth)][task] for task in order} for depth in config["depths"]}
        summary = {}
        if config["method"] != "frozen":
            summary = summarize_run(scores, list(order), config["depths"], config["train_depth"])
            for metrics in summary.values():
                metrics["bwt_trace"] = metrics["bwt"] * (len(order) - 1) / len(order)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid result {path}. {error}") from error
    return Run(path, config, evaluation, order, frozen, summary)


def _read_manifest(run: Run, override: Path | None, cache: dict) -> dict | None:
    path = (override or Path(run.config["manifest"])).expanduser()
    if not path.is_file():
        if override is not None:
            raise ValueError(f"Data manifest is missing at {path}.")
        return None
    path = path.resolve()
    if path not in cache:
        contents = path.read_bytes()
        cache[path] = sha256(contents).hexdigest(), json.loads(contents)
    digest, manifest = cache[path]
    order = manifest["orders"].get(run.config["order"], [])
    if limit := run.config.get("stage_limit"):
        order = order[:limit]
    if digest != run.evaluation["manifest_sha256"] or order != list(run.order):
        raise ValueError(f"Data manifest disagrees with {run.path}.")
    return manifest


def _validate_scope(scope: str, run: Run, manifest: dict | None) -> None:
    split = run.evaluation["eval_split"]
    suite = manifest.get("suite") if manifest else None
    if scope == "dev":
        if split != "dev" or run.config["model"] != "ouro" or (suite is not None and suite != "trace"):
            raise ValueError(f"Development reports require Ouro and TRACE development scores. {run.path}")
    if scope == "main":
        if split != "test" or run.evaluation["eval_cap"] != 0 or run.config["model"] == "toy":
            raise ValueError(f"Main reports require uncapped test evaluation at the primary depths. {run.path}")
        if manifest is None:
            raise ValueError(f"Main reports require a verifiable data manifest. Supply --manifest for {run.path}.")
        if (suite != "trace" or manifest.get("caps", {}).get("test") is not None
                or manifest["orders"][run.config["order"]] != list(run.order)):
            raise ValueError(f"Main reports require the full TRACE task order and test manifest. {run.path}")
        try:
            counts = {task: manifest["tasks"][task]["splits"]["test"]["count"] for task in run.order}
            for depth in run.evaluation["primary_depths"]:
                for task, count in counts.items():
                    if run.frozen[str(depth)][task]["count"] != count:
                        raise ValueError(f"Primary evaluation count differs from the manifest for {task} at depth {depth}. {run.path}")
        except KeyError as error:
            raise ValueError(f"Missing primary evaluation count in {run.path} or its manifest. {error}") from error


def _interval(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "interval_95": None}
    center = fmean(values)
    if len(values) == 1:
        return {"mean": center, "interval_95": None}
    dof = len(values) - 1
    if dof <= len(T_CRITICAL):
        critical = T_CRITICAL[dof - 1]
    else:
        # First two terms of the Student t quantile expansion around the normal quantile.
        z = NormalDist().inv_cdf(0.975)
        critical = z + (z**3 + z) / (4 * dof) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * dof**2)
    spread = critical * stdev(values) / sqrt(len(values))
    return {"mean": center, "interval_95": [center - spread, center + spread]}


def _comparison(methods: dict, left: str, right: str, seeds: set[int]) -> dict:
    lhs = methods.get(left, {})
    rhs = methods.get(right, {})
    paired = sorted(lhs.keys() & rhs.keys())
    reference = lhs[paired[0]]["metrics"] if paired else {}
    metrics = [name for name, value in reference.items() if isinstance(value, (int, float))]
    per_seed = {
        str(seed): {name: lhs[seed]["metrics"][name] - rhs[seed]["metrics"][name] for name in metrics}
        for seed in paired
    }
    return {
        "method": left,
        "baseline": right,
        "paired_seeds": paired,
        "missing_by_method": {left: sorted(seeds - lhs.keys()), right: sorted(seeds - rhs.keys())},
        "delta_by_seed": per_seed,
        "delta": {name: _interval([row[name] for row in per_seed.values()]) for name in metrics},
    }


def _methods_for_depth(runs: list[Run], depth: str) -> dict:
    methods = defaultdict(dict)
    for run in runs:
        if not run.summary:
            continue
        method, seed = run.config["method"], run.config["seed"]
        if seed in methods[method]:
            other = methods[method][seed]["result"]
            raise ValueError(f"Duplicate {method} run for seed {seed}. {other} and {run.path}")
        methods[method][seed] = {"metrics": run.summary[depth], "result": str(run.path)}
    return methods


def _group(key: tuple, runs: list[Run], depth: int, pairs: list[tuple[str, str]], expected_seeds: set[int]) -> dict:
    reference = runs[0]
    depth_key = str(depth)
    methods = _methods_for_depth(runs, depth_key)
    seeds = expected_seeds | {seed for entries in methods.values() for seed in entries}
    if not pairs and len(methods) > 1:
        target = "looplora" if "looplora" in methods else min(methods)
        pairs = [(target, method) for method in sorted(methods) if method != target]
    averages = {}
    for method, entries in sorted(methods.items()):
        by_seed = {str(seed): item for seed, item in sorted(entries.items())}
        metrics = [item["metrics"] for item in by_seed.values()]
        means = {
            name: fmean(entry[name] for entry in metrics)
            for name, value in metrics[0].items() if isinstance(value, (int, float))
        }
        averages[method] = {"seeds": sorted(entries), "mean": means, "by_seed": by_seed}
    model, order, train_depth = key
    frozen = reference.frozen[depth_key]
    return {
        "model": model,
        "order": order,
        "task_order": list(reference.order),
        "train_depth": train_depth,
        "depth": depth,
        "evaluation_set": "primary" if depth in reference.evaluation["primary_depths"] else "panel",
        "evaluation": reference.evaluation,
        "frozen_average": fmean(row["score"] for row in frozen.values()),
        "frozen": frozen,
        "methods": averages,
        "comparisons": [_comparison(methods, left, right, seeds) for left, right in pairs] if seeds else [],
    }


def build_report(
    paths: list[str | Path],
    *,
    scope: str,
    title: str | None = None,
    comparisons: tuple[tuple[str, str], ...] = (),
    expected_seeds: tuple[int, ...] = (),
    manifest: Path | None = None,
) -> dict:
    """Load finished results, validate comparability, and compute matched-seed metrics."""
    if scope not in SCOPES:
        raise ValueError(f"Unknown report scope {scope!r}.")
    complete, incomplete, unmatched = _result_paths(paths)
    manifest_cache = {}
    common_protocol = None
    signatures, budgets, frozen = {}, {}, {}
    runs = defaultdict(list)
    manifest_info = None
    for path in complete:
        run = _read_run(path)
        cfg, evaluation = run.config, run.evaluation
        source = _read_manifest(run, manifest, manifest_cache)
        _validate_scope(scope, run, source)
        if source:
            manifest_info = source.get("suite")
        protocol = tuple(evaluation[key] for key in ("manifest_sha256", "eval_split", "eval_cap", "eval_seed"))
        if common_protocol is not None and common_protocol != protocol:
            raise ValueError(f"Mixed data or evaluation protocol at {path}. Use one corpus, split, cap, and eval seed per report.")
        common_protocol = protocol
        model, order, train_depth = (cfg[key] for key in ("model", "order", "train_depth"))
        cohort = (model, train_depth)
        if signatures.setdefault(cohort, evaluation) != evaluation:
            raise ValueError(f"Incompatible evaluation protocol for {model} at training depth {train_depth}. {path}")
        if cfg["method"] != "frozen":
            budget = tuple(cfg.get(key) for key in TRAINING_BUDGET)
            if budgets.setdefault(cohort, budget) != budget:
                raise ValueError(f"Incompatible training budget protocol for {model} at training depth {train_depth}. {path}")
        signature = json.dumps(evaluation, sort_keys=True)
        for depth, tasks in run.frozen.items():
            for task, base in tasks.items():
                if frozen.setdefault((signature, depth, task), base) != base:
                    raise ValueError(f"Frozen score or evaluation samples differ for {task} at depth {depth}. {path}")
        members = runs[model, order, train_depth]
        if members and members[0].order != run.order:
            raise ValueError(f"Task order disagrees with results for order {order}. {path}")
        members.append(run)
    pairs = list(dict.fromkeys(comparisons))
    if any(left == right or "frozen" in (left, right) for left, right in pairs):
        raise ValueError("Compare two distinct training methods. The common frozen scores are reported separately.")
    return {
        "scope": scope,
        "title": title or f"LoopLoRA {SCOPES[scope].lower()} results",
        "suite": manifest_info,
        "manifest_sha256": common_protocol[0] if common_protocol is not None else None,
        "expected_seeds": sorted(set(expected_seeds)),
        "incomplete": incomplete,
        "unmatched_globs": unmatched,
        "groups": [
            _group(key, group, depth, pairs, set(expected_seeds))
            for key, group in sorted(runs.items()) for depth in sorted(group[0].config["depths"])
        ],
    }


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(row) + " |" for row in (headers, ["---"] * len(headers), *rows)]


def _seeds(seeds: list[int]) -> str:
    return ", ".join(map(str, seeds)) or "—"


def _show_delta(delta: dict | None) -> str:
    if not delta or delta["mean"] is None:
        return "—"
    value = f"{100 * delta['mean']:+.2f}"
    if delta["interval_95"] is None:
        return value
    low, high = delta["interval_95"]
    return f"{value} [{100 * low:+.2f}, {100 * high:+.2f}]"


def render_markdown(report: dict) -> str:
    lines = [f"# {report['title']}", "", f"**{SCOPES[report['scope']]}**", ""]
    if report["manifest_sha256"]:
        suite = f"{report['suite']} " if report["suite"] else ""
        lines.extend([f"Data uses the {suite}manifest `{report['manifest_sha256']}`.", ""])
    lines.extend([
        "Scores are on a 0–100 scale. Differences are in points. Brackets show paired 95% Student t intervals across seeds when at least two pairs are available.",
        "",
    ])
    if report["incomplete"] or report["unmatched_globs"]:
        lines.extend(["## Missing result files", ""])
        lines.extend(f"- `{path}`" for path in report["incomplete"])
        lines.extend(f"- No run matched `{pattern}`" for pattern in report["unmatched_globs"])
        lines.append("")
    if not report["groups"]:
        lines.append("No completed results matched the inputs.")
    for group in report["groups"]:
        counts = [row["count"] for row in group["frozen"].values()]
        count_range = f"{min(counts)}–{max(counts)}" if min(counts) != max(counts) else str(counts[0])
        lines.extend([
            f"## {group['model']} · {group['order']} · training depth {group['train_depth']} · evaluation depth {group['depth']}",
            "",
            f"{group['evaluation_set'].capitalize()} evaluation on the {group['evaluation']['eval_split']} split "
            f"uses {count_range} records per task. Frozen macro score {100 * group['frozen_average']:.2f}.",
            "",
        ])
        rows = [
            [f"`{method}`", _seeds(item["seeds"]), *(f"{100 * item['mean'][key]:.2f}" for key, _ in METHOD_COLUMNS)]
            for method, item in group["methods"].items()
        ]
        if rows:
            lines.extend(_table(["Method", "Seeds", *(title for _, title in METHOD_COLUMNS)], rows))
            lines.append("")
        else:
            lines.extend(["No completed training runs at this depth.", ""])
        rows = []
        for pair in group["comparisons"]:
            missing = " · ".join(
                f"`{method}` {_seeds(seeds)}" for method, seeds in pair["missing_by_method"].items() if seeds
            )
            rows.append([
                f"`{pair['method']}` − `{pair['baseline']}`", _seeds(pair["paired_seeds"]), missing or "—",
                *(_show_delta(pair["delta"].get(key)) for key, _ in PAIR_COLUMNS),
            ])
        if rows:
            lines.extend(_table(["Comparison", "Paired seeds", "Missing by method", *(title for _, title in PAIR_COLUMNS)], rows))
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _pair(value: str) -> tuple[str, str]:
    left, sep, right = value.partition(":")
    if not sep or not left or not right or ":" in right:
        raise argparse.ArgumentTypeError("Expected METHOD:BASELINE.")
    return left, right


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Run directories, results.json files, or quoted globs")
    parser.add_argument("--scope", required=True, choices=SCOPES)
    parser.add_argument("--title")
    parser.add_argument("--output", type=Path, help="Markdown output path. Defaults to standard output.")
    parser.add_argument("--json-output", type=Path, help="Optional JSON artifact with per-seed and per-task results")
    parser.add_argument("--manifest", type=Path, help="Exact data manifest when the recorded path is unavailable")
    parser.add_argument("--compare", action="append", type=_pair, default=[], metavar="METHOD:BASELINE")
    parser.add_argument("--expected-seed", action="append", type=int, default=[], help="Report a planned seed even if both runs are missing")
    args = parser.parse_args(argv)
    if args.output and args.json_output and args.output.resolve() == args.json_output.resolve():
        parser.error("Markdown and JSON outputs require different paths.")
    try:
        report = build_report(
            args.paths, scope=args.scope, title=args.title, comparisons=tuple(args.compare),
            expected_seeds=tuple(args.expected_seed), manifest=args.manifest,
        )
        markdown = render_markdown(report)
        for path, content in (
            (args.output, markdown),
            (args.json_output, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n" if args.json_output else None),
        ):
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
        if args.output is None:
            print(markdown, end="")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

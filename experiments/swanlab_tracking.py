"""Record deferred full-task evaluations and training runs in SwanLab."""

import argparse
from dataclasses import dataclass
import fcntl
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
import signal
from statistics import mean
import subprocess
import sys
import time


PROJECT = "loora"
TRACE_ACCURACY = import_module("experiments.trace-spectral-fisher-depths-seed11.four_depth_report")
TRAIN_FIELDS = ("stage", "epoch", "update", "loss", "batch_loss", "auxiliary_loss", "regularizer",
                "grad_norm", "target_tokens", "seconds")
STAGE_FIELDS = ("loss", "auxiliary_loss", "mean_weighted_regularizer", "clip_fraction", "updates",
                "tokens", "padded_tokens", "train_examples", "seconds", "trainable_parameters",
                "adapter_state_tensor_bytes", "peak_bytes")
CONFIG_FIELDS = ("model", "method", "order", "seed", "rank", "train_depth", "depths", "epochs",
                 "learning_rate", "depth_gain_lr", "sd_amplitude_lr", "train_cap", "max_length",
                 "effective_batch", "microbatch_tokens",
                 "auxiliary_depth_weight", "strength", "spectral_gamma", "spectral_fisher_depths",
                 "spectral_history_rank", "shared_fisher_readouts", "shared_fisher_rank",
                 "probe_width", "calibration_cap", "continuation",
                 "eval_backend", "eval_split", "eval_cap", "primary_depths", "panel_cap",
                 "length", "components", "orthogonality", "head_rank", "head_learning_rate",
                 "momentum", "contrastive_weight", "tap_token_cap")


@dataclass(frozen=True)
class Point:
    stream: str
    step: int
    values: dict


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def scalars(prefix, data, fields):
    return {f"{prefix}/{key}": data[key] for key in fields
            if type(data.get(key)) in (int, float) and isfinite(data[key])}


def training_points(log, steps):
    offsets = {1: 0}
    for stage in range(1, len(steps) + 1):
        offsets[stage + 1] = offsets[stage] + steps[str(stage)]["updates"]
    # The append-only log position preserves every sampled optimizer update,
    # including repeated updates after a retry.
    for line_number, line in enumerate(log, start=1):
        if not line.startswith("{") or not line.endswith("\n"):
            continue
        row = json.loads(line)
        if row.get("event") != "training" or row.get("epoch_end"):
            continue
        stage = row["stage"]
        if stage not in offsets:
            # The previous stage may have committed after the state read.
            break
        values = scalars("train", row, TRAIN_FIELDS)
        values["train/optimizer_update"] = offsets[stage] + row["update"]
        yield Point("train", line_number, values)


def stage_points(steps):
    for stage, row in sorted(steps.items(), key=lambda item: int(item[0])):
        fisher = row.get("calibration", {})
        values = scalars("stage", row, STAGE_FIELDS)
        values.update(scalars("fisher", fisher, ("rank", "tokens", "trace_sum", "captured_trace_sum", "seconds")))
        if fisher.get("trace_sum", 0) > 0:
            values["fisher/captured_trace_fraction"] = fisher["captured_trace_sum"] / fisher["trace_sum"]
        for depth, tokens in fisher.get("tokens_by_depth", {}).items():
            if str(depth).isdecimal() and type(tokens) is int:
                values[f"fisher/calibration_tokens_depth_{depth}"] = tokens
        for depth, passes in fisher.get("readout_passes", {}).items():
            if str(depth).isdecimal() and type(passes) is int:
                values[f"fisher/calibration_passes_depth_{depth}"] = passes
        values.update(scalars("inflora", row.get("inflora", {}),
                              ("min_rank", "max_rank", "threshold", "initialize_tokens", "memory_tokens",
                               "initialize_seconds", "memory_seconds", "min_available_rank", "max_available_rank")))
        values.update(scalars("hide_prompt", row, ("tii_accuracy", "tii_ce_after", "tap_accuracy", "tap_ce_after",
                                                    "tap_positions", "tap_token_gaussians", "calibration_seconds")))
        for depth, gain in enumerate(row.get("depth_gains", ()), start=1):
            if type(gain) in (int, float) and isfinite(gain):
                values[f"depth_gain/loop_{depth}"] = gain
        yield Point("stage", int(stage), values)


def score_metrics(prefix, scores, *, benchmark="trace"):
    if benchmark == "crg":
        report = import_module("experiments.crg-algorithmic-seed11.report")
        totals = report.score_row_metrics(scores)
        values = {f"{prefix}/{metric}": 100 * totals[metric] for metric in
                  ("pass_at_1_macro", "pass_at_1_micro", "format_valid_macro", "format_valid_micro")}
        values.update({f"{prefix}/pass_at_1_count": totals["count"],
                       f"{prefix}/pass_at_1_correct": totals["correct"],
                       f"{prefix}/format_valid_count": totals["format_valid_count"]})
        values.update({f"{prefix}/task_{task}": 100 * point["score"] for task, point in scores.items()})
        values.update({f"{prefix}/format_valid_{task}": 100 * point["format_valid"] / point["count"]
                       for task, point in scores.items()})
        return values

    values = {f"{prefix}/trace_macro": 100 * mean(row["score"] for row in scores.values())}
    values.update({f"{prefix}/task_{task}": 100 * row["score"] for task, row in scores.items()})
    if set(TRACE_ACCURACY.ACCURACY_TASKS).issubset(scores):
        pass_at_1 = TRACE_ACCURACY.pass_at_1(scores, prefix)
        values.update({
            f"{prefix}/pass_at_1_macro": 100 * pass_at_1["macro"],
            f"{prefix}/pass_at_1_micro": 100 * pass_at_1["micro"]["pass_at_1"],
            f"{prefix}/pass_at_1_correct": pass_at_1["micro"]["correct"],
            f"{prefix}/pass_at_1_count": pass_at_1["micro"]["count"],
        })
    return values


def evaluation_points(directory, tasks, depths, frozen=None, *, benchmark="trace"):
    points, complete = [], 0
    task_set = set(tasks)
    for depth in depths:
        stream = f"depth_{depth}"
        prefix = f"eval/{stream}"
        anchor = (frozen or {}).get(str(depth), {})
        full_anchor = anchor.keys() == task_set
        if full_anchor:
            points.append(Point(stream, 0, score_metrics(prefix, anchor, benchmark=benchmark)))
        contiguous = full_anchor
        for stage in range(1, len(tasks) + 1):
            prompted = directory.name in {"hide-prompt", "coda-prompt"}
            if prompted:
                shard = read_json(directory / "evaluation" / f"stage-{stage}.json")
                scores = shard.get("scores", {})
            else:
                shard = read_json(directory / f"evaluation-{stage}-depth-{depth}.json")
                scores = shard.get(str(depth), {})
            if scores.keys() != task_set:
                contiguous = False
                continue
            meta = shard if prompted else shard["_meta"]
            if (meta["stage"], meta["depth"]) != (stage, depth):
                raise ValueError(f"Wrong evaluation identity at stage {stage}, depth {depth} in {directory}.")
            if full_anchor and any(
                scores[task][key] != anchor[task][key] for task in tasks for key in ("count", "ids_sha256")
            ):
                raise ValueError(f"Evaluation sample identities differ from the frozen reference in {directory}.")
            complete += 1
            # An out-of-order worker can finish a later stage first. Publishing
            # the contiguous prefix also makes cloud resume safe.
            if contiguous:
                points.append(Point(stream, stage, score_metrics(prefix, scores, benchmark=benchmark)))
    return points, complete


def result_points(result, depths, last_stage, *, benchmark="trace"):
    metrics = {"immediate": "immediate", "bwt": "bwt", "acquisition": "acquisition", "forward_transfer": "forward_transfer"}
    if benchmark == "crg":
        metrics.update(acquisition="tlg", forward_transfer="fwt")
    for depth in depths:
        key = str(depth)
        summary = result["summary"][key]
        values = score_metrics("final", result["scores"][str(last_stage)][key], benchmark=benchmark)
        values.update({f"final/{label}": 100 * summary[metric] for metric, label in metrics.items()})
        yield Point("final", depth, values)


def collect(root, directory, tasks, depths, *, benchmark="trace"):
    progress = read_json(directory / "training.json") or read_json(directory / "progress.json")
    steps = progress.get("steps", {})
    points = []
    log = directory / "train.log"
    if log.is_file():
        with log.open(encoding="utf-8", errors="replace") as stream:
            points.extend(training_points(stream, steps))
    points.extend(stage_points(steps))
    reference_path = root / "frozen-reference.json"
    if directory.parent in (root / "trace", root / "crg"):
        reference_path = directory.parent / "frozen-reference.json"
    frozen = read_json(reference_path).get("scores", {}).get("0", {})
    evaluation, complete = evaluation_points(directory, tasks, depths, frozen, benchmark=benchmark)
    points.extend(evaluation)
    result = read_json(directory / "results.json")
    expected = len(tasks) * len(depths)
    done = bool(result) and len(evaluation) == expected + len(depths)
    if done:
        points.extend(result_points(result, depths, len(tasks), benchmark=benchmark))
    status = {
        "preflights_completed": sum(read_json(p).get("status") == "passed"
                                    for p in (root / "preflight").glob("*.json")),
        "frozen_depths_completed": max(len(frozen), sum(p.is_file() for p in root.glob("frozen-depth-*.json"))),
        "training_started": int((directory / "started.json").is_file()),
        "training_stages_completed": progress.get("done", 0),
        "evaluation_shards_completed": complete,
        "evaluation_shards_expected": expected,
        "finalized": int(done),
    }
    points.append(Point("progress", sum(status.values()) - expected, scalars("progress", status, status)))
    return points, done


def open_run(swanlab, root, directory, config, sdk_dir, mode):
    label = f"{directory.parent.name} {directory.name}"
    run_id = "looplora_" + sha256(str(directory).encode()).hexdigest()[:20]
    settings = swanlab.Settings(
        interactive=False, terminal={"proxy_type": "none"},
        probe={"hardware": False, "runtime": False, "requirements": False,
               "conda": False, "git": False, "swanlab": False, "monitor": False},
        integration={"webhook": {"url": ""}},
    )
    run = swanlab.init(
        project=PROJECT, group=root.name, experiment_name=f"{root.name} · {label}",
        config={key: config[key] for key in CONFIG_FIELDS if key in config},
        mode=mode, on_online_error="raise", logdir=str(sdk_dir), public=False,
        id=run_id, resume="allow", settings=settings,
    )
    run.define_metric("train/*", section_name="Training")
    run.define_metric("stage/*", section_name="Training stages")
    run.define_metric("fisher/*", section_name="Joint Fisher")
    run.define_metric("inflora/*", section_name="InfLoRA")
    run.define_metric("hide_prompt/*", section_name="HiDe-Prompt calibration")
    run.define_metric("final/*", section_name="Final scores by depth")
    run.define_metric("progress/*", section_name="Progress")
    for depth in config["depths"]:
        run.define_metric(f"eval/depth_{depth}/*", section_name=f"Inference depth {depth}")
    return run


def follow(root, directory, options):
    import swanlab

    config = read_json(directory / "config.json")
    if "training" in config:
        tuning = {name: value for name, value in config.items() if name != "training"}
        config = config["training"] | tuning
    if not config["deferred_evaluation"] or not config["full_task_grid"]:
        raise ValueError("This tracker expects deferred evaluation of the full task grid.")
    manifest = read_json(Path(config["manifest"]))
    benchmark = "crg" if manifest.get("suite") == "crg" else "trace"
    tasks = manifest["orders"][config["order"]]
    if config.get("stage_limit"):
        tasks = tasks[:config["stage_limit"]]
    depths = tuple(sorted(config["depths"]))
    tracking = root / "swanlab" / options.mode / directory.parent.name / directory.name
    tracking.mkdir(parents=True, exist_ok=True)
    sdk_dir = tracking / "sdk"
    sdk_dir.mkdir(exist_ok=True)
    with (tracking / "tracker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A SwanLab watcher is already following {directory}.") from error
        run = open_run(swanlab, root, directory, config, sdk_dir, options.mode)
        seen = {}
        try:
            print(json.dumps({"project": PROJECT, "mode": run.mode, "id": run.id, "logdir": str(run.dir),
                              "url": run.url if run.mode == "online" else None,
                              "trajectory": str(directory.relative_to(root))}), flush=True)
            while True:
                points, done = collect(root, directory, tasks, depths, benchmark=benchmark)
                for point in points:
                    if point.step > seen.get(point.stream, -1) and point.values:
                        run.log(point.values, step=point.step)
                        seen[point.stream] = point.step
                if done or options.once:
                    break
                time.sleep(options.poll_seconds)
        except KeyboardInterrupt:
            run.finish(state="aborted")
            raise
        except Exception as error:
            run.finish(state="crashed", error=type(error).__name__)
            raise
        else:
            run.finish(state="success" if done else "aborted")
    return 0


def supervise(root, options):
    configs = sorted([*root.glob("train/*/*/config.json"), *root.glob("trace/*/config.json"),
                      *root.glob("crg/*/config.json")])
    if not configs:
        raise ValueError(f"No prepared train/order/method/config.json files under {root}.")
    children = []
    try:
        for config in configs:
            directory = config.parent
            relative = directory.relative_to(root)
            output = root / "swanlab" / options.mode / directory.parent.name / directory.name
            output.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-m", "experiments.swanlab_tracking", str(root),
                       "--trajectory", str(relative), "--mode", options.mode,
                       "--poll-seconds", str(options.poll_seconds)]
            if options.once:
                command.append("--once")
            with (output / "tracker.log").open("a") as log:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            children.append((process, relative))
            print(f"Watching {relative} in {PROJECT} ({options.mode}), PID {process.pid}.", flush=True)
        pending = list(children)
        failed = False
        while pending:
            running = []
            for process, relative in pending:
                code = process.poll()
                if code is None:
                    running.append((process, relative))
                elif code:
                    print(f"SwanLab watcher for {relative} exited {code}. See its tracker.log.", file=sys.stderr,
                          flush=True)
                    failed = True
            pending = running
            if pending:
                time.sleep(1)
        return int(failed)
    finally:
        for process, _ in children:
            if process.poll() is None:
                process.terminate()
        for process, _ in children:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Prepared experiment output containing train/order/method runs.")
    parser.add_argument("--mode", choices=("online", "offline"), default="online")
    parser.add_argument("--poll-seconds", type=float, default=15.)
    parser.add_argument("--once", action="store_true", help="Record the available snapshot and exit.")
    parser.add_argument("--trajectory", type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if not isfinite(options.poll_seconds) or options.poll_seconds <= 0:
        parser.error("--poll-seconds must be finite and positive.")
    root = options.study.resolve(strict=True)

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        if options.trajectory is None:
            return supervise(root, options)
        directory = (root / options.trajectory).resolve(strict=True)
        parts = directory.relative_to(root).parts
        archived = len(parts) == 3 and parts[0] == "train"
        comparison = len(parts) == 2 and parts[0] in ("trace", "crg")
        if not (archived or comparison):
            raise ValueError("Select train/order/method or benchmark/method within the study.")
        return follow(root, directory, options)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

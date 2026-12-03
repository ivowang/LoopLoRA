from statistics import mean


def summarize_depth(scores: dict, order: list[str], depth: int) -> dict:
    depth_key = str(depth)
    last = len(order)
    frozen, pre, learned, final = [], [], [], []
    per_task = {}
    for n, task in enumerate(order, start=1):
        records = [scores[str(stage)][depth_key][task] for stage in (0, n - 1, n, last)]
        if len({(record["count"], record["ids_sha256"]) for record in records}) != 1:
            raise ValueError(f"Mismatched evaluation sample sets for {task} at depth {depth}.")
        baseline, before, after, end = [record["score"] for record in records]
        frozen.append(baseline)
        pre.append(before)
        learned.append(after)
        final.append(end)
        per_task[task] = {"frozen": baseline, "before": before, "acquired": after, "final": end}
    bwt = mean(end - after for end, after in zip(final[:-1], learned[:-1])) if last > 1 else 0.
    fwt = mean(a - b for a, b in zip(pre[1:], frozen[1:])) if last > 1 else 0.
    return {"average": mean(final), "frozen_average": mean(frozen), "bwt": bwt, "forgetting": -bwt,
            "immediate": mean(learned), "acquisition": mean(a - b for a, b in zip(learned, pre)),
            "forward_transfer": fwt, "per_task": per_task}


def summarize_run(scores, order, depths, train_depth):
    by_depth = {str(d): summarize_depth(scores, order, d) for d in depths}
    panel_scores = {
        stage: {d: {task: point.get("panel", point) for task, point in entries.items()}
                for d, entries in depths_at_stage.items()}
        for stage, depths_at_stage in scores.items()
    }

    def ids(cube, depth):
        return tuple(cube[str(len(order))][str(depth)][task]["ids_sha256"] for task in order)

    for d in depths:
        result = by_depth[str(d)]
        if ids(scores, d) == ids(scores, train_depth):
            current, reference = result, by_depth[str(train_depth)]
            result["depth_comparison"] = "primary"
        elif ids(panel_scores, d) == ids(panel_scores, train_depth):
            current = summarize_depth(panel_scores, order, d)
            reference = summarize_depth(panel_scores, order, train_depth)
            result["depth_comparison"] = "panel"
        else:
            raise ValueError(f"No matched cross-depth evaluation sample sets for {d} and {train_depth}.")
        result["depth_gain"] = ((current["average"] - current["frozen_average"]) -
                                (reference["average"] - reference["frozen_average"]))
        result["bwt_shift"] = current["bwt"] - reference["bwt"]
    return by_depth

"""从三个匿名联合频数表重算统计量，逐一对照原机发布表。"""

import csv
import io
from collections import Counter, defaultdict
from itertools import chain, product

from .analysis import endpoint, interval, matched, pct, timing
from .schema import (
    ARCHIVE,
    BUDGETS,
    FULL,
    JOINT,
    METHODS,
    MOTIVATION,
    PAIR,
    TAG,
    TASKS,
    WINDOWS,
    indexed,
    require,
)

SCOPES = {**{t: (t,) for t in TASKS}, "first9": TASKS[:-1], "all10": TASKS}
INPUTS = ("joint", "windows", "paths")


def read_tables(folder):
    tables = {}
    for name in INPUTS:
        with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            tables[name] = [
                {k: v if k in ("method", "task", "path") else int(v) for k, v in row.items()}
                for row in csv.DictReader(stream)
            ]
    return tables


def emit(folder, tables, check=False):
    """整数与空值原样输出，百分数统一保留六位小数。"""
    for name, rows in tables.items():
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})
        content = stream.getvalue().encode()
        file = folder / f"{name}.csv"
        if check:
            require(file.is_file() and file.read_bytes() == content, f"请核对 {file.name}")
        else:
            folder.mkdir(exist_ok=True, parents=True)
            file.write_bytes(content)


def group(rows, keys, fields, expected):
    """每项的相同状态只能出现一次。省略的状态频数视为零。"""
    cells = defaultdict(list)
    seen = set()
    names = {*keys, *fields, "count"}
    for row in rows:
        require(row.keys() == names and row["count"] > 0, "联合频数的字段或题数不符")
        key = tuple(row[k] for k in keys)
        state = tuple(row[k] for k in fields)
        require((key, state) not in seen, "联合频数重复")
        seen.add((key, state))
        if "path" in row:
            require(
                row["mixed"] in (0, 1)
                and len(row["path"]) == 10 - TASKS.index(row["task"])
                and set(row["path"]) <= {"0", "1"},
                "阶段路径无效",
            )
        else:
            require(set(state) <= {0, 1}, "联合频数含非二元状态")
        cells[key].append(row)
    require(
        cells.keys() == set(expected)
        and all(sum(r["count"] for r in block) == 256 for block in cells.values()),
        "联合频数覆盖或总数不符",
    )
    return cells


def summarize(blocks, statistic, ci_fields):
    """汇总时保留原任务分层，以各任务实际分母为权重。"""
    tasks = {task: statistic(rows) for task, rows in blocks.items()}
    for label, selected in SCOPES.items():
        row = tasks[label] if label in tasks else statistic(chain.from_iterable(blocks[t] for t in selected))
        lo, hi = interval(tuple(tasks[t][k] for k in ci_fields) for t in selected)
        yield label, row, lo, hi


def endpoints(joint):
    results = []
    for arm, b in product(METHODS, BUDGETS):
        cols = (arm + "_immediate", arm + "_final", "mixed", arm + "_invalid", arm + "_length", "count")
        blocks = {t: [tuple(r[k] for k in cols) for r in joint[b, t]] for t in TASKS}
        for task, cells in blocks.items():
            require(
                all(not (f and invalid) and (task != "ab" or i == f) for i, f, _, invalid, _, _ in cells),
                "末项或格式标记不符",
            )
        for label, row, lo, hi in summarize(blocks, endpoint, ("serial_only", "mixed_only", "rows")):
            results.append(
                dict(
                    method=arm,
                    budget=b,
                    task=label,
                    **row,
                    final_minus_mixed_low=lo,
                    final_minus_mixed_high=hi,
                )
            )
    return results


def marginal(cells, prefix):
    counts = Counter()
    for r in cells:
        state = tuple(r[prefix + suffix] for suffix in ("_immediate", "_final", "_invalid", "_length"))
        counts[state] += r["count"]
    return counts


def comparisons(joint, windows):
    pairs = [(arm, arm, a, b) for arm in METHODS for a, b in WINDOWS]
    pairs.extend(("plain", "inflora", b, b) for b in BUDGETS)
    results = []
    for left, right, a, b in pairs:
        blocks, unflagged = {}, {}
        for t in TASKS:
            if a == b:
                fields = JOINT[1:]
                cells = joint[b, t]
            else:
                fields = PAIR
                cells = windows[left, a, b, t]
                require(
                    marginal(cells, "left") == marginal(joint[a, t], left)
                    and marginal(cells, "right") == marginal(joint[b, t], right),
                    "窗口边际与终点不符",
                )
            blocks[t], unflagged[t] = [], []
            for r in cells:
                point = tuple(r[k] for k in (*fields[:4], "count"))
                blocks[t].append(point)
                if not any(r[k] for k in fields[4:]):
                    unflagged[t].append(point)
        strata = ("shared_right_only", "shared_left_only", "shared")
        for label, row, lo, hi in summarize(blocks, matched, strata):
            subset = matched(chain.from_iterable(unflagged[t] for t in SCOPES[label]))
            results.append(
                dict(
                    left_method=left,
                    right_method=right,
                    left_budget=a,
                    right_budget=b,
                    task=label,
                    **row,
                    shared_low=lo,
                    shared_high=hi,
                    shared_unflagged=subset["shared"],
                    unflagged_left_only=subset["shared_left_only"],
                    unflagged_right_only=subset["shared_right_only"],
                    unflagged_delta=subset["shared_delta"],
                    flagged_delta=row["shared_delta"] - subset["shared_delta"],
                )
            )
    return results


def omissions(ends, pairs):
    """前九项中依次删一项，重新累加其余八项的分子与分母。"""
    groups = defaultdict(list)
    for r in ends:
        if r["task"] in TASKS[:-1]:
            groups["mixed", r["method"], r["budget"], r["budget"]].append(r)
    for r in pairs:
        if r["task"] in TASKS[:-1]:
            groups[r["left_method"], r["right_method"], r["left_budget"], r["right_budget"]].append(r)
    results = []
    for (left, right, a, b), rows in groups.items():
        for omitted in TASKS[:-1]:
            keep = [r for r in rows if r["task"] != omitted]

            def count(field):
                return sum(r[field] for r in keep) if field in keep[0] else None

            total = count("rows")
            gap = count("final_minus_mixed")
            mixed = count("mixed_only")
            shared = count("shared")
            results.append(
                dict(
                    left_method=left,
                    right_method=right,
                    left_budget=a,
                    right_budget=b,
                    omitted=omitted,
                    rows=total,
                    final_minus_mixed=gap,
                    final_minus_mixed_pp=pct(gap, total) if gap is not None else None,
                    mixed_only=mixed,
                    mixed_only_i1=count("mixed_only_i1"),
                    mixed_only_i1_pct=pct(count("mixed_only_i1"), mixed),
                    shared=shared,
                    shared_delta=count("shared_delta"),
                    shared_delta_pp=pct(count("shared_delta"), shared),
                    turnover_delta=count("turnover_delta"),
                    lost_delta=count("lost_delta"),
                )
            )
    return results


def stage_reports(paths, joint):
    prefixes = indexed(
        ARCHIVE / "prefix-tasks.csv",
        lambda r: (int(r["budget"]), int(r["k"]), r["task"]),
        lambda r: r["tag"] == TAG,
    )
    summaries, transitions = [], []
    for arm, b in product(METHODS, FULL):
        tasks, stages = {}, defaultdict(list)
        for pos, t in enumerate(TASKS, 1):
            counts, mixed_only = Counter(), Counter()
            observed, expected = Counter(), Counter()
            for r in paths[arm, b, t]:
                path = r["path"]
                counts[path] += r["count"]
                observed[int(path[0]), int(path[-1]), r["mixed"]] += r["count"]
                if r["mixed"] and path[0] == path[-1] == "0":
                    mixed_only["transient" if "1" in path else "never"] += r["count"]
            for r in joint[b, t]:
                expected[r[arm + "_immediate"], r[arm + "_final"], r["mixed"]] += r["count"]
            require(expected == observed, "阶段路径边际与终点不符")
            for k in range(pos, 11):
                hits = sum(n for path, n in counts.items() if path[k - pos] == "1")
                require(
                    100 * hits / 256 == float(prefixes[b, k, t][arm + "_current"]),
                    f"阶段分数不符 {arm} {b} {k} {t}",
                )
            row, edges = timing(counts)
            row.update(mixed_only_never=mixed_only["never"], mixed_only_transient=mixed_only["transient"])
            tasks[t] = row
            for k, edge in enumerate(edges, pos + 1):
                stages[k].append(dict(task=t, **edge))

        for label, subset in SCOPES.items():
            summary = {key: sum(tasks[t][key] for t in subset) for key in tasks[subset[0]]}
            summaries.append(dict(method=arm, budget=b, task=label, **summary))
        for k, rows in stages.items():
            pooled = {key: sum(r[key] for r in rows) for key in rows[0] if key != "task"}
            for edge in [*rows, dict(task="previous", **pooled)]:
                transitions.append(dict(method=arm, budget=b, stage=k, new_task=TASKS[k - 1], **edge))
    return summaries, transitions


def official(rows):
    """核对 90 个逐项单元、9 个宏平均、180 组在两时点的逐题计数。"""

    def target(row):
        return row["tag"] == TAG

    tasks = indexed(ARCHIVE / "tasks.csv", lambda r: (int(r["budget"]), r["task"]), target)
    means = indexed(ARCHIVE / "exposure.csv", lambda r: int(r["budget"]), target)
    changes = indexed(
        MOTIVATION / "changes.csv", lambda r: (r["method"], int(r["budget"]), r["task"]), target
    )
    require((len(tasks), len(means), len(changes)) == (90, 9, 180), "原机发布表覆盖不全")
    for row in rows:
        arm, b, t = row["method"], row["budget"], row["task"]
        if t == "first9":
            continue
        if t == "all10":
            ref = means[b]
        else:
            ref = tasks[b, t]
            changes_row = changes[arm, b, t]
            cols = (
                "rows",
                "immediate",
                "final",
                "both",
                "lost",
                "gained",
                "neither",
                "lost_invalid",
                "lost_length",
            )
            require(
                all(row[k] == int(changes_row[k]) for k in cols)
                and int(ref["position"]) == TASKS.index(t) + 1
                and ref["metric"] == "pass@1",
                f"原逐题得失不符 {arm} {b} {t}",
            )
        for field in ("immediate", "final", "mixed"):
            name = "mixed" if field == "mixed" else f"{arm}_{field}"
            require(100 * row[field] / row["rows"] == float(ref[name]), f"原机成绩不符 {arm} {b} {t}")


def reports(data):
    joint = group(data["joint"], ("budget", "task"), JOINT, product(BUDGETS, TASKS))
    windows = group(
        data["windows"],
        ("method", "left_budget", "right_budget", "task"),
        PAIR,
        ((m, a, b, t) for m, (a, b), t in product(METHODS, WINDOWS, TASKS)),
    )
    paths = group(
        data["paths"], ("method", "budget", "task"), ("mixed", "path"), product(METHODS, FULL, TASKS)
    )
    ends = endpoints(joint)
    official(ends)
    pairs = comparisons(joint, windows)
    summary, stages = stage_reports(paths, joint)
    return dict(
        endpoints=ends, matched=pairs, timing=summary, stages=stages, omissions=omissions(ends, pairs)
    )

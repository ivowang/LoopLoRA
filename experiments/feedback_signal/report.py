"""Report group counts and per-response rates. Preserve all seed-level estimates."""

from collections import Counter
from itertools import product

from experiments.order_scale.design import DOMAINS, ORDERS

from .ledger import Ledger, exposure, work_totals
from .metrics import DRAWS, HIST, comparison, signal
from .schema import BATCH, BLOCK, DOM, QUARTERS, WINDOW


def rollup(rows, keys, pooled):
    """Add integer numerators and denominators before forming any rates."""
    buckets = {}
    for row in rows:
        values = {k: v for k, v in row.items() if k not in keys}
        for key in product(*[(row[k], "all") if k in pooled else (row[k],) for k in keys]):
            buckets.setdefault(key, Counter()).update(values)
    for key, sums in buckets.items():
        yield dict(zip(keys, key, strict=True), **sums)


def position(schedule, domain):
    if schedule not in ORDERS or domain == "all":
        return ""
    return 1 + [DOMAINS[k] for k in schedule].index(domain)


def total_hist(rows):
    return {k: sum(r[k] for r in rows) for k in HIST}


def schedules(ledger):
    whole, parts = [], []
    for run, n in ledger.views:
        for d in DOM:
            key = dict(seed=run.seed, steps=n, schedule=run.order[:3], domain=d)
            blocks = ledger.blocks[run, d][: exposure(n) // BLOCK]
            sft = work_totals(ledger.mci_prefix(run.seed, "sft", d, n))[0] if ledger.with_sft else 0
            whole.append(dict(**key, sft_tokens=sft, **total_hist(blocks)))
            width = len(blocks) // QUARTERS
            for q in range(QUARTERS):
                counts = total_hist(blocks[q * width : (q + 1) * width])
                parts.append(dict(**key, quarter=q + 1, **counts))

    keys = ("seed", "steps", "schedule", "domain")
    groups = list(rollup(whole, keys, ("seed", "domain")))
    quarters = list(rollup(parts, (*keys, "quarter"), ("seed",)))
    for row in groups + quarters:
        row.update(position=position(row["schedule"], row["domain"]), **signal(row))
        if "quarter" in row:
            length = exposure(row["steps"]) // QUARTERS
            last = length * row["quarter"]
            row.update(first=last - length + 1, last=last)
        elif not ledger.with_sft:
            row["sft_tokens"] = ""
    return groups, quarters


def positions(groups, seeds):
    indexed = {(r["seed"], r["schedule"], r["domain"]): r for r in groups if r["steps"] == 192}
    for seed, domain, pos in product((*seeds, "all"), DOM, (1, 2, 3)):
        orders = [k for k in ORDERS if position(k, domain) == pos]
        counts = total_hist([indexed[seed, k, domain] for k in orders])
        stats = signal(counts)
        yield dict(
            seed=seed,
            domain=domain,
            position=pos,
            orders="+".join(orders),
            distinct_groups=stats["groups"] // (2 if pos == 1 else 1),
            **counts,
            **stats,
        )


def pairs(ledger):
    keys = ("seed", "left", "domain", "quarter")
    for row in rollup(ledger.pairs.values(), keys, ("seed", "domain", "quarter")):
        yield dict(
            seed=row["seed"],
            left=row["left"],
            right="MIX",
            steps=192,
            domain=row["domain"],
            quarter=row["quarter"],
            **comparison(row),
        )


def workloads(ledger):
    keys = ("seed", "objective", "order")
    trials = []
    for run, logical in ledger.windows.items():
        row = dict(
            seed=run.seed,
            objective=run.objective,
            order=run.order,
            trials=1,
            shared_steps=run.shared,
        )
        for which, windows in (("logical", logical), ("physical", logical[run.shared // WINDOW :])):
            steps = WINDOW * len(windows)
            row[f"{which}_steps"] = steps
            row[f"{which}_prompts"] = steps * BATCH
            row[f"{which}_answers"] = steps * BATCH * (DRAWS if run.rl else 1)
            for k in ("tokens", "inputs", "active_us"):
                row[f"{which}_{k}"] = sum(w[k] for w in windows)
        trials.append(row)
    for row in rollup(trials, keys, ("seed", "order")):
        for which in ("logical", "physical"):
            row[f"{which}_active_s"] = row.pop(f"{which}_active_us") / 1_000_000
        yield row


def reports(data):
    ledger = Ledger(data)
    groups, quarters = schedules(ledger)
    tables = dict(
        schedules=groups,
        quarters=quarters,
        pairs=list(pairs(ledger)),
        workloads=list(workloads(ledger)),
    )
    if not ledger.partial:
        tables["positions"] = list(positions(groups, ledger.seeds))
    for rows in tables.values():
        for row in rows:
            row["n_seeds"] = len(ledger.seeds) if row["seed"] == "all" else 1
    return tables

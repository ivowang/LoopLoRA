"""Reconstruct registered logical trajectories from anonymous, non-overlapping counts."""

from experiments.order_scale.design import DOMAINS, SEEDS, Run, budgets, step_owner
from .metrics import CELLS, DRAWS, STATES, WINS, require, valid_amounts, validate_mass
from .schema import BATCH, BLOCK, DOM, FIELDS, MAIN, QUARTERS, WINDOW, scope

TEXT = ("objective", "order", "domain", "left")


def index(data, name, keys):
    records = {}
    for row in data[name]:
        require(set(row) == set(FIELDS[name]), f"Unexpected {name} columns")
        for k, v in row.items():
            ok = type(v) is str if k in TEXT else type(v) is int and v >= 0
            require(ok, f"Invalid {name} value")
        key = tuple(row[k] for k in keys)
        require(key not in records, f"Duplicate {name} cell")
        records[key] = row
    return records


def exposure(steps):
    return steps * BATCH // len(DOM)


def work_totals(rows):
    return tuple(sum(r[k] for r in rows) for k in ("tokens", "inputs"))


def matched_windows(run):
    """For each contiguous cost window, identify its within-domain window(s)."""
    count = run.steps // (len(DOM) * WINDOW)
    if run.order in ("RR", "MIX"):
        # Every 48 updates the three domains have each advanced by 192 questions.
        for i in range(count):
            yield slice(i * len(DOM), (i + 1) * len(DOM)), DOM, i
    else:
        for stage, letter in enumerate(run.order[:3]):
            for i in range(count):
                start = stage * count + i
                yield slice(start, start + 1), (DOMAINS[letter],), i


class Ledger:
    def __init__(self, data):
        require(set(data) == set(FIELDS), "Unexpected source tables")
        work = index(data, "work", ("seed", "objective", "order", "end_step"))
        hist = index(data, "histograms", ("seed", "order", "domain", "block"))
        self.pairs = index(data, "paired", ("seed", "left", "domain", "quarter"))
        self.seeds = sorted({s for s, *_ in work})
        self.partial = len(self.seeds) == 1
        self.with_sft = any(obj == "sft" for _, obj, *_ in work)
        require(self.partial or tuple(self.seeds) == SEEDS, "Incomplete seed scope")
        self.runs = scope(self.seeds[0] if self.partial else None, self.with_sft)
        self.views = [
            (r, n)
            for s in self.seeds
            for n in ((192,) if self.partial else (48, 96, 192))
            for r in budgets(s, "rl", n)
            if not self.partial or r.order in MAIN
        ]

        # Require exactly the registered physical suffixes, never another copy of a prefix.
        require(
            set(work)
            == {
                (r.seed, r.objective, r.order, i)
                for r in self.runs
                for i in range(r.shared + WINDOW, r.steps + 1, WINDOW)
            },
            "Wrong work coverage",
        )
        require(
            set(hist)
            == {
                (r.seed, r.order, d, i)
                for r in self.runs
                if r.rl
                for d in DOM
                if not (r.parent and d == DOMAINS[r.order[0]])
                for i in range(1, exposure(r.steps) // BLOCK + 1)
            },
            "Wrong histogram coverage",
        )
        require(
            set(self.pairs)
            == {
                (s, left, d, q)
                for s in self.seeds
                for left in ("MCI", "RR")
                for d in DOM
                for q in range(1, QUARTERS + 1)
            },
            "Wrong pair coverage",
        )
        for row in work.values():
            n = BATCH * WINDOW * (DRAWS if row["objective"] == "rl" else 1)
            require(
                row["inputs"] >= row["tokens"] >= n and row["active_us"] > 0, "Invalid work amounts"
            )
            if row["objective"] == "rl":
                require((row["inputs"] - row["tokens"]) % DRAWS == 0, "Invalid prompt cost")
        for row in hist.values():
            require(
                sum(row[k] for k in WINS) == BLOCK
                and valid_amounts(BLOCK * DRAWS, row["limit"], row["tokens"]),
                "Impossible histogram",
            )
            validate_mass(row)

        self.windows, self.blocks = {}, {}
        for r in self.runs:
            self.windows[r] = [
                work[r.seed, r.objective, step_owner(r, i).order, i]
                for i in range(WINDOW, r.steps + 1, WINDOW)
            ]
            if r.rl:
                for d in DOM:
                    owner = r.parent if r.parent and d == DOMAINS[r.order[0]] else r
                    self.blocks[r, d] = [
                        hist[r.seed, owner.order, d, i]
                        for i in range(1, exposure(r.steps) // BLOCK + 1)
                    ]
        self.check_costs()
        self.check_pairs()

    def mci_prefix(self, seed, objective, d, n):
        # Same within-domain examples. The full MCI trajectory has pure 16-update windows.
        rows = self.windows[Run(seed, objective, "MCI")]
        first = DOM.index(d) * len(rows) // len(DOM)
        return rows[first : first + n // (len(DOM) * WINDOW)]

    def check_costs(self):
        if self.with_sft:
            for d in DOM:
                costs = {work_totals(self.mci_prefix(s, "sft", d, 192)) for s in self.seeds}
                require(len(costs) == 1, "Supervised domain totals differ across seeds")
        width = WINDOW * BATCH // BLOCK
        for r in self.runs:
            if not r.rl:
                continue
            windows = self.windows[r]
            if self.with_sft:
                sft = self.windows[Run(r.seed, "sft", r.order)]
                for x, y in zip(windows, sft, strict=True):
                    require(
                        x["inputs"] - x["tokens"] == DRAWS * (y["inputs"] - y["tokens"]),
                        "Prompt lengths differ between objectives",
                    )
            for section, domains, i in matched_windows(r):
                part = slice(i * width, (i + 1) * width)
                units = [h for d in domains for h in self.blocks[r, d][part]]
                generated, inputs = work_totals(windows[section])
                require(sum(h["tokens"] for h in units) == generated, "Mismatched generation cost")
                pure = [self.mci_prefix(r.seed, "rl", d, r.steps)[i] for d in domains]
                require(
                    inputs - generated == sum(w["inputs"] - w["tokens"] for w in pure),
                    "Different prompt cost for matched question sets",
                )
                if self.with_sft:
                    matched = [self.mci_prefix(r.seed, "sft", d, r.steps)[i] for d in domains]
                    require(
                        work_totals(sft[section]) == work_totals(matched),
                        "Mismatched supervision cost",
                    )

    def check_pairs(self):
        for (seed, left, d, q), cells in self.pairs.items():
            size = exposure(192) // QUARTERS
            require(sum(cells[k] for k in CELLS) == size, "Wrong pair count")
            for side, name in enumerate((left, "MIX")):
                start = (q - 1) * size // BLOCK
                units = self.blocks[Run(seed, "rl", name), d][start : start + size // BLOCK]
                zero = sum(row["c0"] for row in units)
                full = sum(row["c8"] for row in units)
                margins = [
                    sum(cells[k] for k in CELLS if k.split("_")[side] == state) for state in STATES
                ]
                require(margins == [zero, size - zero - full, full], "Mismatched pair margin")

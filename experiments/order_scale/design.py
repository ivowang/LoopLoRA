"""Immutable prompt schedules. Within-domain order never depends on the training arm."""

from dataclasses import dataclass
import hashlib
from itertools import permutations
import os
from pathlib import Path

SEEDS = (211, 307, 401)
DOMAINS = {"M": "math", "C": "code", "I": "if"}
ORDERS = tuple("".join(z) for z in permutations("MCI"))
FULL = (*ORDERS, "RR", "MIX")
EXTRA = {48: "MCI16", 96: "MCI32"}
PARENT = {"MIC": "MCI", "CMI": "CIM", "ICM": "IMC", "MCI16": "MCI", "MCI32": "MCI"}


def out():
    return Path(os.environ["OS_ROOT"])


@dataclass(frozen=True)
class Run:
    seed: int
    objective: str
    order: str

    def __post_init__(self):
        if (
            self.seed not in SEEDS
            or self.objective not in ("rl", "sft")
            or self.order not in (*FULL, *EXTRA.values())
        ):
            raise ValueError("Unregistered run")

    @classmethod
    def parse(cls, key):
        s, obj, order = key.split("-")
        r = cls(int(s), obj, order)
        if r.key != key:
            raise ValueError("Noncanonical run")
        return r

    @property
    def key(self):
        return f"{self.seed}-{self.objective}-{self.order}"

    @property
    def rl(self):
        return self.objective == "rl"

    @property
    def steps(self):
        return {"MCI16": 48, "MCI32": 96}.get(self.order, 192)

    @property
    def parent(self):
        return (
            Run(self.seed, self.objective, PARENT[self.order])
            if self.order in PARENT
            else None
        )

    @property
    def shared(self):
        return self.steps // 3 if self.parent else 0

    @property
    def folder(self):
        return out() / "runs" / self.key


def training():
    return [
        Run(s, obj, k)
        for s in SEEDS
        for obj in ("sft", "rl")
        for k in (
            "MCI",
            "CIM",
            "IMC",
            "MIX",
            "RR",
            "MIC",
            "CMI",
            "ICM",
            "MCI16",
            "MCI32",
        )
    ]


def budgets(seed, obj, n):
    if n not in (*EXTRA, 192):
        raise ValueError("Unknown exposure")
    return [Run(seed, obj, k) for k in (FULL if n == 192 else (EXTRA[n], "RR", "MIX"))]


def step_owner(run, step):
    if step not in range(1, run.steps + 1):
        raise ValueError("Out-of-range step")
    return run.parent if step <= run.shared else run


def path(run, step, kind="steps"):
    src = step_owner(run, step).folder
    if kind == "checkpoint":
        return src / f"step-{step:03d}.pt"
    if kind == "branch":
        return src / f"branch-{step:03d}.pt"
    if kind == "steps":
        return src / "steps" / f"{step:03d}.json"
    if kind == "replies":
        return src / "replies" / f"{step:03d}.json.gz"
    raise ValueError(kind)


def timeline(run):
    # In addition to the 3 stage endpoints, save boundaries for all matched budgets.
    return sorted(
        {
            step
            for n in (48, 96, 192)
            if n <= run.steps
            for step in (n // 3, 2 * n // 3, n)
        }
    )


def fork_at(run):
    return {r.shared for r in training() if r.parent == run}


def sampling(seed):
    return f"order-scale/rl/{seed}"


def spec(run):
    from experiments.posttraining.train import recipe

    settings = recipe(("mixed" if run.order == "MIX" else "seq") + "-" + run.objective)
    return dict(
        settings,
        seed=run.seed,
        adapter_seed=run.seed + 1,
        engine_seed=101,
        sampling_stream=sampling(run.seed) if run.rl else None,
    )


def shuffle_key(seed, uid):
    return hashlib.sha256(f"order-scale/prompts/{seed}/{uid}".encode()).digest()


def batches(run, rows):
    if len(rows) != 2304 or len({r["uid"] for r in rows}) != 2304:
        raise ValueError("Expected 2304 unique training prompts")
    d = {
        k: sorted(
            (x for x in rows if x["domain"] == v),
            key=lambda r: shuffle_key(run.seed, r["uid"]),
        )
        for k, v in DOMAINS.items()
    }
    if any(len(x) != 768 for x in d.values()):
        raise ValueError("Unbalanced domains")
    if run.order == "MIX":
        return [
            [d[k][i + j] for j in range(4) for k in DOMAINS] for i in range(0, 768, 4)
        ]
    size = 4 * run.steps
    if run.order == "RR":
        return [d[k][i : i + 12] for i in range(0, size, 12) for k in DOMAINS]
    return [d[k][i : i + 12] for k in run.order[:3] for i in range(0, size, 12)]


def prompt_order(schedule):
    return [[p["uid"] for p in row] for row in schedule]

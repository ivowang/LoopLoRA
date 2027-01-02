"""Public integer tables and their fixed units of aggregation."""

from pathlib import Path

from experiments.order_scale.design import DOMAINS, Run, training
from .metrics import CELLS, HIST

DOC = Path(__file__).resolve().parents[2] / "docs/empirical_study/feedback-signal"
MAIN = ("MCI", "RR", "MIX")
DOM = tuple(DOMAINS.values())
BATCH = 12
BLOCK = 48  # questions from one domain
WINDOW = 16  # updates on one trajectory
QUARTERS = 4
FIELDS = {
    "histograms": ("seed", "order", "domain", "block", *HIST),
    "paired": ("seed", "left", "domain", "quarter", *CELLS),
    "work": ("seed", "objective", "order", "end_step", "tokens", "inputs", "active_us"),
}


def scope(main_seed=None, with_sft=False):
    if main_seed is not None:
        return [
            Run(main_seed, obj, order)
            for obj in (("rl", "sft") if with_sft else ("rl",))
            for order in MAIN
        ]
    # Use the first RL trajectory to recover the common (question, domain) pool.
    return sorted(training(), key=lambda r: not r.rl)

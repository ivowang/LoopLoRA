"""Read committed metadata and CPU audit receipts. Never open a reply or training example."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import fsum, isclose

from experiments.order_scale.design import batches, path, prompt_order, sampling, step_owner
from experiments.order_scale.replay_review import confirm_replay
from experiments.posttraining.common import digest

from .metrics import DRAWS, LIMIT, histogram, joint, require, signal
from .schema import BATCH, BLOCK, DOM, FIELDS, MAIN, QUARTERS, WINDOW, scope


@dataclass
class Evidence:
    config: dict
    seal: dict
    audit: dict
    rows: list
    groups: list


def read(run):
    root = run.folder
    config, seal, audit = (
        json.loads((root / f"{key}.json").read_bytes()) for key in ("config", "complete", "audit")
    )
    confirm_replay(run, seal, audit)
    rows = [json.loads(path(run, i).read_bytes()) for i in range(1, run.steps + 1)]
    groups = []
    if run.rl:
        payload = (root / "groups.json").read_bytes()
        require(sha256(payload).hexdigest() == audit["groups"], "Group file hash changed")
        groups = json.loads(payload)
        columns = {"uid", "domain", "wins", "tokens", "limit"}
        require(
            isinstance(groups, list)
            and all(
                isinstance(g, dict)
                and g.keys() == columns
                and isinstance(g["uid"], str)
                and g["uid"]
                and g["domain"] in DOM
                for g in groups
            ),
            "Unexpected group schema",
        )
        require(
            len(groups) == BATCH * run.steps and audit["replayed"] == DRAWS * len(groups),
            "Incomplete replay",
        )
    return Evidence(config, seal, audit, rows, groups)


def check_work(rows, audit):
    require(
        len(rows) == audit["completed"]
        and sum(r["tokens"] for r in rows) == audit["tokens"]
        and sum(r["inputs"] for r in rows) == audit["inputs"]
        # The audit and analysis environments may use different float summation algorithms.
        and isclose(
            fsum(r["step_s"] for r in rows), audit["active_s"], rel_tol=1e-13, abs_tol=1e-9
        ),
        "Trajectory work differs from audit",
    )


def check_rewards(row, groups):
    def fractions(counts):
        stats = signal(counts)
        n = stats["groups"]
        return dict(
            all_wrong=counts["c0"] / n,
            all_right=counts["c8"] / n,
            mixed=stats["varied"] / n,
            reward=stats["successes"] / stats["responses"],
        )

    counts = histogram(groups)
    require(row["tokens"] == counts["tokens"], "Different generation tokens")
    require(
        row["truncation"] == counts["limit"] / (BATCH * DRAWS)
        and all(row[k] == v for k, v in fractions(counts).items())
        and row["domains"]
        == {
            d: fractions(histogram([g for g in groups if g["domain"] == d]))
            for d, n in row["counts"].items()
            if n
        },
        "Grouped rewards differ from journal",
    )


def verify(run, bundle, pool, parent):
    cfg, seal, audit = bundle.config, bundle.seal, bundle.audit
    rows, groups = bundle.rows, bundle.groups
    require(
        seal["signature"] == cfg
        and audit["signature"] == digest(cfg)
        and audit["arm"] == cfg["arm"] == run.key
        and cfg["steps"] == run.steps
        and cfg["shared"] == audit["shared"] == run.shared
        and cfg["parent"] == (run.parent.key if run.parent else None)
        and audit["initial"] == cfg["initial"]
        and seal["adapter"] == rows[-1]["adapter"],
        "Invalid seal or audit",
    )
    require(digest(rows) == seal["steps"] == audit["trajectory"], "Unsealed journal")
    settings = cfg["settings"]
    require(
        settings["seed"] == run.seed
        and settings["adapter_seed"] == run.seed + 1
        and settings["engine_seed"] == 101
        and settings["group"] == (DRAWS if run.rl else 1)
        and settings["objective"] == ("grpo" if run.rl else "ce")
        and settings["sampling_stream"] == (sampling(run.seed) if run.rl else None)
        and settings["batch"] == BATCH
        and settings["limit"] == LIMIT,
        "Wrong sampling settings",
    )
    if run.parent:
        require(
            str(run.shared) in parent.seal["branches"]
            and rows[: run.shared] == parent.rows[: run.shared]
            and groups[: BATCH * run.shared] == parent.groups[: BATCH * run.shared],
            "Different shared prefix",
        )
    schedule = batches(run, pool)
    ids = prompt_order(schedule)
    require(digest(ids) == cfg["order"] == audit["order"], "Different prompt order")
    for i, (row, block) in enumerate(zip(rows, schedule, strict=True)):
        require(
            row["step"] == i + 1
            and row["arm"] == step_owner(run, i + 1).key
            and row["prompts"] == ids[i],
            "Wrong journal owner, step or prompt order",
        )
        domains = [x["domain"] for x in block]
        require(row["counts"] == {d: domains.count(d) for d in DOM}, "Wrong domain counts")
        require(
            type(row["tokens"]) is int
            and type(row["inputs"]) is int
            and row["inputs"] >= row["tokens"] >= BATCH
            and row["step_s"] > 0,
            "Invalid step work",
        )
        if run.rl:
            part = groups[i * BATCH : (i + 1) * BATCH]
            require([g["uid"] for g in part] == ids[i], "Wrong group order")
            require([g["domain"] for g in part] == domains, "Wrong group domain")
            check_rewards(row, part)
    check_work(rows, audit)
    check_work(rows[run.shared :], audit["physical"])


def record_run(data, run, bundle):
    for i in range(run.shared, run.steps, WINDOW):
        block = bundle.rows[i : i + WINDOW]
        data["work"].append(
            dict(
                seed=run.seed,
                objective=run.objective,
                order=run.order,
                end_step=i + WINDOW,
                tokens=sum(r["tokens"] for r in block),
                inputs=sum(r["inputs"] for r in block),
                active_us=round(1_000_000 * fsum(r["step_s"] for r in block)),
            )
        )
    if run.rl:
        private = bundle.groups[BATCH * run.shared :]
        for domain in DOM:
            groups = [g for g in private if g["domain"] == domain]
            for i in range(0, len(groups), BLOCK):
                data["histograms"].append(
                    dict(
                        seed=run.seed,
                        order=run.order,
                        domain=domain,
                        block=i // BLOCK + 1,
                        **histogram(groups[i : i + BLOCK]),
                    )
                )


def record_pairs(data, seed, arms):
    # Split each domain independently. The global step differs between the three schedules.
    size = 768 // QUARTERS
    for domain in DOM:
        groups = {k: [g for g in arm if g["domain"] == domain] for k, arm in arms.items()}
        for left in ("MCI", "RR"):
            for q in range(QUARTERS):
                part = slice(q * size, (q + 1) * size)
                data["paired"].append(
                    dict(
                        seed=seed,
                        left=left,
                        domain=domain,
                        quarter=q + 1,
                        **joint(groups[left][part], groups["MIX"][part]),
                    )
                )


def extract(main_seed=None, with_sft=False):
    data = {name: [] for name in FIELDS}
    proofs, fixed, paired = {}, {}, {}
    pool = None
    for run in scope(main_seed, with_sft):
        try:
            proof = read(run)
            if pool is None:
                pool = [{"uid": g["uid"], "domain": g["domain"]} for g in proof.groups]
            verify(run, proof, pool, proofs.get(run.parent))
            for key in ("code", "corpus", "model", "verifier", "warm", "initial", "settings"):
                # The initial adapter is seed-specific. verify() already binds each
                # random stream to its seed. Check all other settings across seeds.
                identity = (
                    key,
                    run.seed if key == "initial" else None,
                    run.objective if key == "settings" else None,
                )
                value = proof.config[key]
                if key == "settings":
                    value = {
                        k: v
                        for k, v in value.items()
                        if k not in ("seed", "adapter_seed", "sampling_stream")
                    }
                require(fixed.setdefault(identity, value) == value, "Changed study configuration")
            proofs[run] = proof
            record_run(data, run, proof)
            if run.rl and run.order in MAIN:
                paired.setdefault(run.seed, {})[run.order] = proof.groups
        except (OSError, KeyError, TypeError, IndexError, json.JSONDecodeError):
            raise ValueError(f"{run.key}: incomplete audit evidence") from None
        except ValueError as exc:
            raise ValueError(f"{run.key}: {exc}") from None
    for seed, arms in paired.items():
        record_pairs(data, seed, arms)
    return data

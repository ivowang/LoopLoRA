"""Match the saved Q/V factors to immutable task-boundary records in the motivation study."""

import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

TAGS = ("ouro-trace", "inkling-trace", "ouro-crg", "inkling-crg")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def history_shapes(method, records):
    """Do not assume every projection adds a nonzero-rank update at every task."""
    result = []
    prev = None
    for stage, record in enumerate(records, 1):
        require(record.get("stage", stage) == stage, "Training stages out of order")
        if method == "fisher":
            keys = record["branches"]
            require(len(keys) == stage and (stage == 1 or keys[:-1] == prev), "Fisher history")
            result.append(stage)
        else:
            require(method == "inflora", method)
            keys = record["factors"]
            if stage == 1:
                prev = {name: [] for name in keys}
            require(keys.keys() == prev.keys(), "InfLoRA projection set")
            for name, values in keys.items():
                old = prev[name]
                require(values[: len(old)] == old and len(values) - len(old) in (0, 1), "InfLoRA history")
            result.append({name: len(v) for name, v in keys.items()})
        prev = keys
    return result


def prefix(weights, counts):
    if isinstance(counts, int):
        return {k: {"all": {"branches": x["all"]["branches"][:counts]}} for k, x in weights.items()}
    return {k: {"updates": x["updates"][: counts[k]], "subspace": None} for k, x in weights.items()}


@lru_cache(maxsize=4)
def tasks(source, tag):
    require(tag in TAGS, tag)
    table = read_csv(source / "docs/studies/peft-scaling-replication/splits.csv")
    rows = [r for r in table if tag.endswith(r["benchmark"])]
    require(len(rows) == (10 if tag.endswith("crg") else 8), "Task count")
    return tuple(r["task"] for r in rows)


@dataclass(frozen=True)
class Run:
    method: str
    tag: str
    budget: int

    @property
    def slug(self):
        return f"{self.method}/{self.tag}/{self.budget}"

    @property
    def arm(self):
        return f"cl{self.budget // 1000:03d}"

    def archive(self, source):
        exp = source / "experiments"
        if self.method == "inflora":
            return exp / f"inflora_scaling/records/{self.tag}/inflora-{self.budget}.zip"
        if self.tag == "ouro-crg":
            return exp / "ouro_peft_scaling/report/records.zip"
        if self.tag == "inkling-trace":
            return source / "docs/studies/inflora-scaling/archive-inkling-trace.zip"
        return exp / f"peft_replication/report/{self.tag}/records.zip"

    def path(self, step):
        if self.method == "inflora":
            return f"inflora-20261222/{self.slug}/models/{step:06d}.pt"
        if self.tag == "ouro-crg":
            return f"scaling-checkpoints-512k-20261216/factors/{self.arm}/{step:04d}.pt"
        root = "replication-ouro-native-20261218" if self.tag == "ouro-trace" else "replication-20261217"
        return f"{root}/training/{self.tag}/{self.arm}/models/{self.budget}.pt"

    def boundaries(self, source):
        if self.method == "inflora":
            folder, flag = f"{self.slug}/records/", "closed"
        elif self.tag == "ouro-crg":
            folder, flag = f"train/{self.arm}/", "calibration"
        else:
            folder, flag = f"training/{self.tag}/{self.arm}/records/", "calibration"
        with ZipFile(self.archive(source)) as z:
            events = [
                json.loads(z.read(k))
                for k in z.namelist()
                if k.startswith(folder) and k.endswith(".json") and Path(k).stem.isdigit()
            ]
        rows = sorted((r for r in events if r.get(flag) is not None), key=lambda r: r["step"])
        require(len(rows) == len(tasks(source, self.tag)) and rows[-1]["examples"] == self.budget, self.slug)
        require(
            all(r.get("arm", self.arm) == self.arm and r.get("tag", self.tag) == self.tag for r in rows),
            "Source identity",
        )
        history_shapes(self.method, rows)
        return rows

    def reference(self, source):
        events = self.boundaries(source)
        end = events[-1]
        key = end.get("model") or end["sha256"]
        return {
            "method": self.method,
            "tag": self.tag,
            "budget": self.budget,
            "path": self.path(end["step"]),
            "model": key,
            "steps": [r["step"] for r in events],
            "hashes": [digest(r.get("branches", r.get("factors"))) for r in events],
        }

    def verified(self, source, storage):
        """File hash, all task prefix hashes and the number of updates must agree before decoding."""
        import torch
        from experiments.peft_replication.engine import hashes
        from experiments.inflora_scaling.engine import fingerprints

        events = self.boundaries(source)
        ref = self.reference(source)
        path = storage / ref["path"]
        require(sha(path) == ref["model"], f"Checkpoint file mismatch: {self.slug}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(len(state) == (48 if self.tag.startswith("ouro") else 24), "Projection count")

        def key(x):
            return digest(hashes(x) if self.method == "fisher" else fingerprints(x, False))

        require(key(state) == ref["hashes"][-1], "Unmatched full weights")
        stages = history_shapes(self.method, events)
        for counts, expected in zip(stages, ref["hashes"], strict=True):
            require(key(prefix(state, counts)) == expected, f"Wrong factors at a task boundary: {self.slug}")
        return state, stages, ref


def runs(source):
    for tag in TAGS:
        for i in range(9 if tag == "inkling-trace" else 10):
            yield Run("fisher", tag, 1000 << i)
        root = source / "experiments/inflora_scaling" / "evidence" / tag
        for path in sorted(root.glob("inflora-*.json")):
            meta = json.loads(path.read_text())
            if meta["k"] == len(tasks(source, tag)) and meta["examples"] == meta["budget"]:
                run = Run("inflora", tag, meta["budget"])
                if run.archive(source).is_file():
                    require(meta["model"] == run.reference(source)["model"], "InfLoRA record mismatch")
                    yield run


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--verify", type=Path, help="Also check the weights under the copied data root.")
    opts = cli.parse_args()
    for r in runs(opts.source):
        if opts.verify:
            print(json.dumps(r.verified(opts.source, opts.verify)[2], sort_keys=True), flush=True)
        else:
            print(r.reference(opts.source)["path"])


if __name__ == "__main__":
    main()

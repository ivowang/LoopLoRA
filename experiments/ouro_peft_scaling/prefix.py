"""Read-only provenance of the eight-budget study published at c1d677f."""

from experiments.ouro_crg_full_sft.common import digest, read, sha
from .protocol import BOUNDARY, CL, INITIAL_GRID, MIX, STEPS, TASKS, marks, require

# Exact source hashes from the first publication. Its sampling and update
# signatures are checked over the original prefix, never relabeled as new code.
INITIAL_FILES = {
    "protocol.py": "4e04d875a934d62953885eb3c1bd242384f95a8647a323e7163f3d68f6a8ab8f",
    "train.py": "c93fb2efebe821b530422547f305082130a9b1ba8618b66d276e0a4021395633",
    "evaluate.py": "43544a5edae91c7cacf46efd281514b6cb631b4b26feb76bd12431da89efe43b",
}
RECORDS = "3559cbc899af63cb8eef66e952c1d4e739485f1c2e0f8faaaf2e987e96956973"
LOGS = "e7a41c6d752b15ed064a1c5ef79de49fb91d3cddc96a198dec2cee6c9c76dc94"
FACTORS = "7fcee8e2115d065b3f47bb23a8c80f4fd38552831c95bd7f50ab404a8709a0f6"
RESUME = "e314907e2fa10c71817c576085b8854e0a0df74fc6e43817a0cd4f039dabf15b"


def initial_sources(files):
    return {name: INITIAL_FILES.get(name.rsplit("/", 1)[1], key)
            if name.startswith("experiments/ouro_peft_scaling/") else key
            for name, key in files.items()}


def is_initial(manifest):
    return manifest["version"]["config"]["grid"] == list(INITIAL_GRID)


def manifest_for(root, arm, step):
    folder = root/"train"/arm
    data = read(folder/"manifest.json")
    if arm == MIX and step > BOUNDARY and is_initial(data):
        return read(folder/"continuation.json")
    return data


def check_initial(root, logs=None):
    """Match every earlier training record and every generation byte for byte."""
    files = ["lengths.json.gz"]
    arms = (MIX, *(CL[b] for b in INITIAL_GRID))
    for arm in arms:
        files.append(f"train/{arm}/manifest.json")
        files.extend(f"train/{arm}/{s:04}.json" for s in marks(arm) if s <= BOUNDARY)
    for b in INITIAL_GRID:
        for a in (MIX, CL[b]):
            for task in TASKS:
                for kind, ext in (("dev", ".jsonl.gz"), ("replay", ".json.gz")):
                    base = f"{kind}/{a}/{STEPS[b]:04}/{task}"
                    files.extend((base+".json", base+ext))
    require(len(files) == 749 and digest({f: sha(root/f) for f in files}) == RECORDS,
            "An original observation, manifest or checkpoint record changed")
    last = read(root/"train"/MIX/f"{BOUNDARY:04}.json")
    require((last["sha256"], last["resume"], last["optimizer_step"], last["examples"]) ==
            (FACTORS, RESUME, BOUNDARY, INITIAL_GRID[-1]), "Invalid continuation anchor")
    if logs is not None:
        names = [*arms, "dev-cl128-final4", "dev-cl128-final5", "dev-mixed-final4",
                 "dev-mixed-final6", "eval5-1cl", "eval5-mixed-1k", "eval5-next", "eval5-rest",
                 "eval6-b", "eval6-cl008", "eval7-b", "eval7-next", "replay-cl128-final6",
                 "replay-cl128-final7", "replay-mixed-final7", "replay6-a", "replay6-b",
                 "replay7-b", "replay7-next"]
        require(len(names) == 28 and digest({f+".log": sha(logs/(f+".log")) for f in names}) == LOGS,
                "Original logs changed")
    return dict(through_step=BOUNDARY, records=RECORDS, logs=LOGS, factors=FACTORS, resume=RESUME)

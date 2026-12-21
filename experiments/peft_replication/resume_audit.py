"""Verify the three in-task Inkling TRACE migrations using isolated, unscored replays."""
from argparse import ArgumentParser
import fcntl
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from experiments.ouro_crg_full_sft.common import atomic, digest, read, sha, write
from .engine import hashes
from .evidence import directory
from .ledger import dependencies
from .protocol import HERE, check, root
from .restart_check import overlap
from .serial import device, idle

TAG = "inkling-trace"
# Each pause lies inside a task. The next 128 updates contain no calibration.
PAUSES = {
    "mixed": (17152, (17175, 17200, 17225)),
    "cl512": (15744, (15750, 15775)),
    "cl128": (7040, (7050, 7075)),
}
BLOCK = 128


def archive():
    return root()/"diagnostics"/TAG/"reallocation-20261221"


def state_hash(value):
    """Ignore serialization filenames and storage placement, preserve tensor bits."""
    if isinstance(value, torch.Tensor):
        raw = value.detach().cpu().contiguous().numpy().tobytes()
        return digest([str(value.dtype), list(value.shape), hashlib.sha256(raw).hexdigest()])
    if isinstance(value, dict):
        return digest(["dict", [(k, state_hash(v)) for k, v in sorted(value.items())]])
    if isinstance(value, (tuple, list)):
        return digest([type(value).__name__, [state_hash(v) for v in value]])
    return digest(value)


def state_file(arm, step):
    return archive()/f"{arm}-{step:06d}.pt"


def record(arm, step):
    return directory(TAG, arm)/"records"/f"{step:06d}.json"


def retain(arm, step):
    """Copy a committed snapshot before the next commit rotates it away."""
    src = directory(TAG, arm)/"resume"/f"{step:06d}.pt"
    dest = state_file(arm, step)
    expected = read(record(arm, step))["restart"]
    if not dest.exists():
        with atomic(dest) as draft:
            copyfile(src, draft)
            check(sha(draft) == expected, "Snapshot changed during capture")
    check(sha(dest) == expected, "Invalid preserved restart")


def verify_state(arm, step, file, rec):
    check(sha(file) == rec["restart"], "Different recovery file")
    data = torch.load(file, map_location="cpu", weights_only=True)
    check((rec["tag"], rec["arm"], rec["step"]) == (TAG, arm, step) and
          all(rec[k] == data[k] for k in ("step", "signature", "stage")) and
          hashes(data["weights"]) == rec["branches"], "Detached state")
    opt = data["optimizer"]["state"]
    check(len(opt) == 48 and all(int(s["step"]) == rec["optimizer_step"] and
          all(torch.isfinite(s[k]).all() for k in ("exp_avg", "exp_avg_sq")) for s in opt.values()),
          "Different AdamW step or invalid moment")
    hist = data["history"]
    check(len(hist) == 24 and all(len(h) == rec["stage"] - 1 for h in hist), "Missing Fisher state")
    return {k: state_hash(v) for k, v in data.items()}


def archived_pause(arm, before):
    """Bind the interrupt-time files to the live log prefix and the original record."""
    step = before["step"]
    tip = archive()/f"{arm}-latest.json"
    original = archive()/f"{arm}.log"
    active = root()/"logs"/f"{TAG}-{arm}.log"
    check(read(tip) == dict(record=sha(record(arm, step)), step=step,
                            signature=before["signature"], sha256=before["restart"]),
          "Detached migration checkpoint")
    data = original.read_bytes()
    with active.open("rb") as f:
        check(f.read(len(data)) == data, "Changed original log prefix")
        resumed = json.loads(f.readline())
    events = [json.loads(x) for x in data.splitlines() if x.startswith(b'{"time":')]
    committed = [e for e in events if e["event"] == "commit"]
    check(committed and all(committed[-1][k] == before[k] for k in ("step", "stage", "examples", "tokens"))
          and (resumed["event"], resumed["tag"], resumed["arm"], resumed["start"]) ==
          ("loading", TAG, arm, step), "Changed migration log boundary")
    return dict(original_log=sha(original), original_tip=sha(tip), loading=resumed)


def inspect(arm):
    start, steps = PAUSES[arm]
    end = start + BLOCK
    before, after = (read(record(arm, g)) for g in (start, end))
    evidence = overlap(arm, start, steps, tag=TAG)
    pause = archived_pause(arm, before)
    check(after["parent"] == evidence["restart_record"] and before["stage"] == after["stage"]
          and before["gpu"] != after["gpu"] and before["uuid"] != after["uuid"]
          and after["gpu"] in ("4", "5", "6", "7") and after["gpu"] == pause["loading"]["gpu"]
          and after["optimizer_step"] - before["optimizer_step"] == BLOCK and
          len(after["updates"]) == BLOCK and after["updates"][0]["g"] == start + 1 and
          all(u["init"] is None for u in after["updates"]), "Discontinuous in-task restart")
    old, new = (verify_state(arm, g, state_file(arm, g), rec)
                for g, rec in ((start, before), (end, after)))
    check(old["history"] == new["history"], "Fisher history changed within a task")
    return dict(evidence, tag=TAG, pause=pause, original_gpu=before["gpu"], resumed_gpu=after["gpu"],
                stage=after["stage"], optimizer_step=[before["optimizer_step"], after["optimizer_step"]],
                examples=[before["examples"], after["examples"]], tokens=[before["tokens"], after["tokens"]],
                stop=end, updates=digest(after["updates"]), before=old, after=new)


def prepare(arm, target):
    """Create a private training root with no links back to production checkpoints."""
    check(target.is_dir() and not any(target.iterdir()), "Require an empty scratch directory")
    start = PAUSES[arm][0]
    home = Path("training")/TAG/arm
    files = (Path("identity")/f"{TAG}.json", Path("diagnostics")/TAG/"prefill.json",
             Path("diagnostics/inkling/softcap.json"), Path("preflight")/TAG/"mixed.json",
             Path("preflight")/TAG/"cl.json", home/"manifest.json", home/"records"/f"{start:06d}.json")
    for path in files:
        (target/path).parent.mkdir(parents=True, exist_ok=True)
        copyfile(root()/path, target/path)
    dst = target/home
    (dst/"resume").mkdir()
    copyfile(state_file(arm, start), dst/"resume"/f"{start:06d}.pt")
    rec = read(record(arm, start))
    write(dst/"latest.json", dict(record=sha(record(arm, start)), step=start,
                                  signature=rec["signature"], sha256=rec["restart"]))
    return dst


def replay(arm):
    gpu = device()
    check(gpu in "4567", "Use one of GPUs 4 to 7")
    identity = dependencies(TAG, archived=True)
    info = inspect(arm)
    check(info["resumed_gpu"] != gpu, "Replay on a different physical GPU")
    end = info["stop"]
    lock = root()/"devices"/f"{gpu}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle, TemporaryDirectory(dir=archive()) as tmp:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = prepare(arm, Path(tmp))
        idle(gpu)
        cmd = [sys.executable, "-Bu", "-m", f"{__package__}.inkling", TAG, arm, "--stop", str(end)]
        subprocess.run(cmd, env=dict(os.environ, REP_ROOT=tmp), pass_fds=(handle.fileno(),), check=True)
        new = read(folder/"records"/f"{end:06d}.json")
        original = read(record(arm, end))
        check(new["gpu"] == gpu and new["uuid"] != original["uuid"] and
              all(new[k] == original[k] for k in ("parent", "signature", "updates", "branches",
                  "optimizer_step", "stage", "tokens", "examples")) and
              new["calibration"] is None and new["model"] is None, "Replay changed an update")
        observed = verify_state(arm, end, folder/"resume"/f"{end:06d}.pt", new)
        check(observed == info["after"], "Different state after replay")
    return dict(info, replay_gpu=gpu, replay_state=observed, replay_updates=digest(new["updates"]),
                identity=identity, exact=True)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("action", choices=("retain", "inspect", "replay"))
    cli.add_argument("arm", choices=PAUSES)
    args = cli.parse_args()
    if args.action == "retain":
        retain(args.arm, PAUSES[args.arm][0] + BLOCK)
    elif args.action == "inspect":
        print(inspect(args.arm))
    else:
        result = replay(args.arm)
        path = HERE/"diagnostics"/TAG/f"{args.arm}-restart.json"
        check(not path.exists() or read(path) == result, "Existing replay differs")
        write(path, result)
        print(path, sha(path))

"""Read-only comparison with the full two-device Inkling text model.

No training checkpoint, generation batch, or score is written by this program.
Its only outputs are comparison receipts in a separate diagnostics directory.
"""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from importlib import import_module
import gzip
import json
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch

from experiments.ouro_crg_full_sft.common import digest, lock, log, read, sha, write
from experiments.ouro_peft_order.replay import merge
from looplora.inkling import load_inkling
from looplora.run import EVAL_TOKENS
from . import audit, engine, inkling, inkling_decode
from .evidence import chain, directory, prepared
from .inkling_evidence import prompt_data
from .ledger import dependencies
from .protocol import GRID, SEED, TAGS, check, inputs, root, settings
from .resume_audit import state_hash
from .serial import idle


def devices(compact=False):
    cards = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    check(len(cards) == len(set(cards)) == (1 if compact else 2) and set(cards) <= set("4567")
          and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID",
          "Use one allocated GPU" if compact else "Select two distinct allocated GPUs in PCI bus order")
    return cards


@contextmanager
def reserve(compact=False):
    cards = devices(compact)
    with ExitStack() as stack:
        for card in sorted(cards):
            stack.enter_context(lock(root()/"devices"/f"{card}.lock"))
            idle(card)
        yield cards


def reference():
    """Load directly from the released snapshot, without the single-card storage loader."""
    import accelerate
    import transformers
    check(str(torch.__version__) == "2.14.0+cu130" and transformers.__version__ == "5.25.1"
          and accelerate.__version__ == "1.13.0" and torch.cuda.device_count() == 2
          and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Reference environment")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    backend = load_inkling(Path(os.environ["INKLING_SNAPSHOT"]), "cuda:0", torch.bfloat16,
                           checkpointing=True)
    storage = import_module("experiments.trace-native-ce-seed11.inkling_storage")
    tensors = backend.model.state_dict()
    check(len(tensors) == 693 and {t.device for t in tensors.values()} ==
          {torch.device("cuda:0"), torch.device("cuda:1")}, "Incomplete two-device state")
    records = {k: storage.tensor_record(v) for k, v in tensors.items()}
    signature = storage.state_digest(records)
    check(signature == storage.STATE_SHA256, "Different reference weights")
    log("reference_loaded", tensors=len(tensors), sha256=signature)
    return backend, signature


def same_calibration(actual, expected):
    # JSON converts depth keys to strings. Time is the only excluded field.
    def canonical(value):
        return json.loads(json.dumps({k:v for k,v in value.items() if k != "seconds"}))
    check(canonical(actual) == canonical(expected), "Fisher calibration changed")


def observed_update(model, examples):
    """Record the tensors on either side of the ordinary clip and fused AdamW update."""
    clip = torch.nn.utils.clip_grad_norm_
    before = []
    def capture(params, *args, **kwargs):
        check(params is model.params and len(params) == 48 and not before, "Unexpected clipping call")
        before.append(state_hash([p.grad for p in params]))
        return clip(params, *args, **kwargs)
    with patch.object(torch.nn.utils, "clip_grad_norm_", capture):
        stats = model.update(examples)
    check(len(before) == 1, "Missing gradient capture")
    return stats, dict(gradients=before[0], parameters=state_hash(model.params),
                       optimizer=state_hash(model.opt.state_dict()))


def training(backend, tag, arm, final):
    """Replay the complete first budget in memory, with no optimizer state carried in."""
    mixed = arm == "mixed"
    check((mixed or arm == "cl001") and final["examples"] == 1000, "Use the first budget")
    data = engine.train_data(tag, backend)
    model = engine.Engine(tag, mixed, backend)
    schedule, _ = prepared(tag, arm)
    tasks = settings(tag)[2]
    home = directory(tag, arm)
    updates, commits, steps, rows = [], [], [], 0
    for path in sorted((home/"records").glob("*.json")):
        if int(path.stem) > final["step"]:
            break
        rec = read(path)
        for u in rec["updates"]:
            g = len(updates)+1
            batch = schedule.batches[g-1]
            init = model.activate() if model.opt is None else None
            got, proof = observed_update(model, [data[t][j] for t,j in batch])
            update = dict(g=g, batch=digest(batch), init=init, **got)
            check(update == u, f"Reference update mismatch at {tag}/{arm}/{g}: {update} vs {u}")
            updates.append(update)
            steps.append(proof)
            if g == 1 or g % 10 == 0:
                log("reference_update", tag=tag, arm=arm, step=g)
        step = len(updates)
        check(step == rec["step"] and rec["stage"] == model.stage and
              all(int(model.opt.state[p]["step"]) == rec["optimizer_step"] for p in model.params),
              "Different stage or AdamW step")
        if step in schedule.ends:
            indices = schedule.cal[model.stage-1]
            task = tasks[model.stage-1]
            log("reference_calibration", tag=tag, arm=arm, task=task, rows=len(indices))
            result = model.calibrate([data[model.stage-1][i] for i in indices])
            same_calibration(dict(result, task=task, indices=indices), rec["calibration"])
            rows += len(indices)
        state = model.snapshot()
        check(engine.hashes(state["weights"]) == rec["branches"], "Different adapter after update")
        commits.append(sha(path))
        log("reference_commit", tag=tag, arm=arm, step=step, record=commits[-1])
    check(len(updates) == final["step"] and rec == final and (mixed or model.opt is None),
          "Incomplete comparison")
    histories = None
    if not mixed:
        path = home/"resume"/f"{final['step']:06}.pt"
        check(sha(path) == final["restart"], "Serial recovery file changed")
        actual = torch.load(path, map_location="cpu", weights_only=True)
        histories = state_hash(state["history"])
        check(histories == state_hash(actual["history"]), "Different Fisher columns")
    return dict(steps=len(updates), tokens=sum(u["tokens"] for u in updates), calibration_rows=rows,
                updates_sha256=digest(updates), commits=commits, history_sha256=histories,
                step_hashes=steps)


def same_tokens(sequences, saved, task, index):
    check(len(sequences) == len(saved), "Reference batch size changed")
    for j, (left,right) in enumerate(zip(sequences, saved, strict=True)):
        if left != right:
            offset = next((k for k,(a,b) in enumerate(zip(left,right)) if a != b),
                          min(len(left), len(right)))
            raise ValueError(f"Token mismatch at {task} batch {index}, row {j}, token {offset}")


def generation(backend, tag, arm, rec):
    """Merge one immutable adapter into the untouched base. Check IDs through first EOS."""
    n = rec["examples"]
    path = directory(tag, arm)/"models"/f"{n}.pt"
    weights = torch.load(path, weights_only=True, map_location="cpu")
    check(sha(path) == rec["model"] and engine.hashes(weights) == rec["branches"], "Adapter changed")
    tasks = settings(tag)[2]
    merge(backend, weights, 1 if arm == "mixed" else len(tasks))
    backend.model.eval()
    home = root()/"eval"/tag/arm/str(n)/"primary"
    batches, tokens, rows = [], 0, 0
    for task, dev in zip(tasks, inputs(tag, "dev"), strict=True):
        _, _, meta = audit.verify(tag, n, arm, rec, task, dev, kind="primary")
        cap = EVAL_TOKENS[task]
        prompts = prompt_data(tag, task, cap)
        for part, (indices, width, chunk) in enumerate(inkling_decode.groups(prompts, cap)):
            block = home/"blocks"/task/f"{part:04}.json.gz"
            check(sha(block) == meta["blocks"][part], "Changed primary batch")
            saved = json.loads(gzip.decompress(block.read_bytes()))
            got = inkling_decode.generate(backend, prompts, indices, width, chunk, cap)
            same_tokens(got, saved["ids"], task, part)
            rows += len(got)
            tokens += sum(map(len, got))
            batches.append([task, part, meta["blocks"][part], digest(got)])
            log("reference_batch", tag=tag, arm=arm, examples=n, task=task, part=part, rows=len(got))
    check((len(batches), rows) == ((28, 2560) if tag == "inkling-crg" else (41, 1683)),
          "Missing reference batches")
    return dict(batches=len(batches), rows=rows, tokens=tokens, batches_sha256=digest(batches))


def run(tag, action, arm, n, stage_vocab=False, compact=False):
    check(tag in TAGS[1:] and action in ("train","generate") and n in GRID
          and (action == "generate" or n == GRID[0])
          and (not compact or (action == "train" and not stage_vocab))
          and arm in ("mixed",f"cl{n//1000:03d}"), "Invalid reference request")
    code = sha(Path(__file__))
    layout = "compact" if compact else "expanded"
    out = root()/"diagnostics"/tag/layout/f"{action}-{arm}-{n}.json"
    with reserve(compact) as cards, lock(out.with_suffix(".lock")):
        check(not out.exists(), "Use a fresh destination for the comparison")
        identity = dependencies(tag, archived=True)
        rec = chain(tag, arm, tensors=True)[n]
        tic = monotonic()
        if compact:
            backend = engine.initialize(tag)
            signature = import_module("experiments.trace-native-ce-seed11.inkling_storage").STATE_SHA256
            stage_vocab = tag == "inkling-trace"
        else:
            backend, signature = reference()
        if stage_vocab:
            from .trace_decode import stage_vocabulary
            stage_vocabulary(backend)
        with inkling.native(backend), patch.object(backend, "postprocess_logits",
                                                 inkling.bounded_softcap(backend.postprocess_logits)):
            compare = training if action == "train" else generation
            result = compare(backend, tag, arm, rec)
        report = dict(tag=tag, arm=arm, examples=n, action=action, code=code,
                      identity=identity, state_sha256=signature, cards=cards, layout=layout,
                      gpu=[str(torch.cuda.get_device_properties(i).uuid) for i in range(len(cards))],
                      vocab_staged=stage_vocab, peak=[torch.cuda.max_memory_allocated(i) for i in range(len(cards))],
                      seconds=monotonic()-tic, model=rec["model"], exact=True, comparison=result)
        check(sha(Path(__file__)) == code and not out.exists(), "Changed code or duplicate receipt")
        write(out, report)
        log("reference_verified", path=str(out), result=digest(result))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag", choices=TAGS[1:])
    cli.add_argument("action", choices=("train", "generate"))
    cli.add_argument("arm", choices=("mixed", "cl"))
    cli.add_argument("--budget", type=int, choices=GRID, required=True)
    cli.add_argument("--stage-vocab", action="store_true")
    cli.add_argument("--compact", action="store_true", help="Capture single-device training gradients")
    args = cli.parse_args()
    run(args.tag, args.action, "mixed" if args.arm == "mixed" else f"cl{args.budget//1000:03d}",
        args.budget, args.stage_vocab, args.compact)

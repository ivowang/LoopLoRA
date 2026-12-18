"""Original Ouro SDPA and padded inputs for the complete TRACE budget grid.

Use the shared schedules and resumable optimizer loop. Never instantiate the
packed model, replace a decoder method, or read an adapter from the earlier run.
"""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from importlib.util import find_spec
from inspect import getfile
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from experiments.ouro_crg_full_sft.common import lock, log, read, sha, snapshot, write
from looplora.backends import OuroBackend
from looplora.training import AdapterBank, METHODS, _autocast, microbatches, pack_examples, readout_losses
from . import engine, preflight, train
from .protocol import ARMS, HERE, REPO, check, root, settings


TAG = "ouro-trace"
ARCHIVE = "ouro-trace-native"
MARKER = "native-ouro.json"
MODULES = ("engine", "protocol", "train", "ouro_native", "preflight")
RECIPE = dict(tag=TAG, attention="sdpa", batch_rows=16, padded_positions=8192,
              checkpointing="non-reentrant", readouts=[2, 2, 3, 3, 4, 4], calibration_rows=4,
              depth=4, entry="experiments.peft_replication.ouro_native")


def code_id(tag):
    check(tag == TAG, "Native Ouro TRACE only")
    return {n: sha(HERE/f"{n}.py") for n in MODULES}


def prepare():
    """Initialize an isolated root, refusing any earlier experiment state."""
    target = root()/MARKER
    with lock(root()/"setup.lock"):
        if target.exists():
            check(read(target) == RECIPE, "Wrong native run")
            return
        check(not any((root()/name).exists() for name in ("identity","preflight","training","eval")),
              "Use a new REP_ROOT for native Ouro")
        write(target, RECIPE)


def require_root():
    check((root()/MARKER).is_file() and read(root()/MARKER) == RECIPE,
          "Expected a separate, initialized native Ouro root")


def native_backend(tag):
    check(tag == TAG, "Unexpected model")
    backend = engine.initialize(tag)
    model = backend.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    source = Path(getfile(type(model)))
    check(type(backend) is OuroBackend and type(model).__name__ == "OuroForCausalLM" and
          model.config._attn_implementation == "sdpa" and model.is_gradient_checkpointing and
          sha(source) == sha(snapshot()/"modeling_ouro.py") and
          all(Path(getfile(type(layer))) == source and layer.gradient_checkpointing and
              Path(getfile(type(layer.self_attn))) == source for layer in model.model.layers),
          "Expected unmodified Ouro decoder layers from the pinned snapshot")
    log("native_ouro", source=sha(source), blocks=len(model.model.layers), **RECIPE)
    return backend


class NativeOuro(engine.Engine):
    """Reuse adapter, Fisher, AdamW and restore routines, keeping native padded CE."""
    def __init__(self, tag, mixed, backend):
        check(tag == TAG and type(backend) is OuroBackend, "Native Ouro only")
        # The generic constructor would construct PackedOuro for this tag.
        self.tag, self.mixed, self.backend = tag, mixed, backend
        self.model, self.bench, self.tasks, self.depth = settings(tag)
        self.base = [(p, p._version) for p in backend.model.parameters()]
        self.bank = AdapterBank(backend, METHODS["lora" if mixed else "shared_fisher_lora"], self.depth, 2.)
        self.fast = None
        self.stage, self.opt, self.params = 0, None, []
        self.cal_batch = RECIPE["calibration_rows"]
        self.readouts = list(RECIPE["readouts"])
        self.check_base()

    def update(self, examples):
        check(self.opt is not None and self.fast is None, "Missing native training context")
        n = sum(len(ex.target_ids) for ex in examples)
        self.opt.zero_grad(set_to_none=True)
        losses = []
        for group in microbatches(examples, RECIPE["batch_rows"], RECIPE["padded_positions"]):
            batch = pack_examples(group, self.backend.tokenizer.pad_token_id, "cuda")
            with _autocast(self.bank, "cuda"):
                ce, _ = readout_losses(self.backend, batch, self.depth, 0.)
            (ce/n).backward()
            losses.append(ce.detach())
            del ce
        penalty = 0.
        if self.stage > 1:
            reg = .1*self.bank.penalty()/(self.stage-1)
            check(reg.requires_grad, "No historical gradient")
            reg.backward()
            penalty = float(reg.detach())
        check(all(p.grad is not None for p in self.params), "Missing LoRA gradient")
        norm = torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
        self.opt.step()
        ce = float(torch.stack(losses).sum()) / n
        check(math.isfinite(ce) and math.isfinite(penalty), "Non-finite objective")
        return dict(ce=ce, tokens=n, norm=float(norm), reg=penalty, micro=len(losses))


@contextmanager
def session():
    """Select the lifecycle hooks in the two drivers, leaving the model untouched."""
    require_root()
    with ExitStack() as stack:
        for driver in (train, preflight):
            stack.enter_context(patch.object(driver, "Engine", NativeOuro))
            stack.enter_context(patch.object(driver, "initialize", native_backend))
        stack.enter_context(patch.object(train, "code_id", code_id))
        yield


def pilot(method):
    require_root()
    target = root()/"preflight"/TAG/f"{method}.json"
    def store(path, evidence):
        check(path == target and evidence["method"] == method, "Unexpected native pilot destination")
        write(path, dict(evidence, recipe=RECIPE, code=code_id(TAG)))
    with lock(target.with_suffix(".lock")), session(), patch.object(preflight, "write", store):
        check(not target.exists() and not (root()/"training").exists(), "Refusing to replace a pilot")
        preflight.pilot(TAG, method == "mixed")


def native_identity():
    from .dependencies import dependency_record
    require_root()
    base = dependency_record(TAG)
    for name in ("ouro", "precision"):
        del base["sources"][(HERE/f"{name}.py").relative_to(REPO).as_posix()]
    for name in ("ouro_native", "dependencies"):
        src = HERE/f"{name}.py"
        base["sources"][src.relative_to(REPO).as_posix()] = sha(src)
    check(set(base["preflight"]) == {"mixed.json", "cl.json"}, "Run both native pilots first")
    initial = set()
    for method in ("mixed", "cl"):
        p = read(root()/"preflight"/TAG/f"{method}.json")
        check(p["tag"] == TAG and p["method"] == method and p["recipe"] == RECIPE and
              p["code"] == code_id(TAG) and p["restart_identical"] and p["merge_identical"]
              and p["stage"] == (1 if method=="mixed" else 2), "Unverified native preflight")
        initial.add(p["initial"])
    check(len(initial) == 1, "Different native initialization")
    lib = Path(find_spec("transformers").origin).parent
    shared = ("modeling_layers.py", "modeling_utils.py", "masking_utils.py",
              "integrations/sdpa_attention.py", "generation/utils.py")
    return dict(base, recipe=RECIPE, transformers_sources={name:sha(lib/name) for name in shared})


def freeze():
    dest = root()/"identity"/f"{TAG}.json"
    with lock(root()/"setup.lock"):
        expected = native_identity()
        if dest.exists():
            check(read(dest) == expected, "Native dependency drift")
        else:
            write(dest, expected)
        print("Native Ouro identity", sha(dest))


def verify(*, archived=False, full=False):
    require_root()
    path = root()/"identity"/f"{TAG}.json"
    identity = read(path)
    check(identity["recipe"] == RECIPE and (not full or identity == native_identity()),
          "Incorrect native training identity")
    if archived:
        check(sha(path) == sha(HERE/"preflight"/ARCHIVE/"dependencies.json"),
              "Different published native training identity")
    for name, key in identity["sources"].items():
        check(sha(REPO/name) == key, f"Changed native source {name}")
    for name, key in identity["preflight"].items():
        check(sha(root()/"preflight"/TAG/name) == key and
              (not archived or key == sha(HERE/"preflight"/ARCHIVE/name)),
              "Native pilot changed")
    return sha(path)


def run(arm, stop=None, *, archived=False):
    from .evidence import chain
    verify(archived=archived, full=True)
    with lock(train.train_dir(TAG, arm)/"train.lock"), session():
        chain(TAG, arm, recovery=True, tensors=True)
        train.train(TAG, arm, stop=stop)
        chain(TAG, arm, recovery=True, tensors=True)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("action", choices=("prepare","pilot-mixed","pilot-cl","freeze",*ARMS))
    cli.add_argument("--stop", type=int)
    cli.add_argument("--archived", action="store_true", help="Require the published pilot and dependency hashes")
    args = cli.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action.startswith("pilot-"):
        pilot(args.action[6:])
    elif args.action == "freeze":
        freeze()
    else:
        run(args.action, args.stop, archived=args.archived)
    check(f"{__package__}.ouro" not in sys.modules, "Packed Ouro imported into native worker")

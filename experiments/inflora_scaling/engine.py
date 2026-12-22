"""Native teacher forcing, task-local InfLoRA state, and continuous mixed LoRA."""
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import time

import torch

from experiments.ouro_crg_full_sft.common import read, sha
from experiments.ouro_crg_full_sft.model import encoded
from experiments.ouro_peft_order.train import factors
from experiments.peft_replication import engine as old, inkling, train as driver
from experiments.peft_replication.native_generation import validate_model
from looplora.inflora import energy_threshold, Subspace
from looplora.inflora_layer import InfLoRALinear
from looplora.training import AdapterBank, METHODS, _autocast, microbatches, pack_examples, readout_losses
from .protocol import (HERE, REPO, LR, RANK, SEED, check, device, inputs, lengths, recipe, rep,
                       settings)


def identity(tag):
    sources = [HERE/(name+".py") for name in ("engine","protocol","prefix","preflight")]
    sources.extend(REPO/"looplora"/f"{name}.py" for name in ("lora","adapters","run","scoring","crg_scoring"))
    sources.extend(rep.HERE/f"{name}.py" for name in ("engine","protocol","ouro_native","native_generation","inkling","train"))
    sources.extend(rep.HERE.parent/path for path in ("ouro_crg_full_sft/model.py","ouro_peft_order/train.py",
                                                    "ouro_peft_scaling/protocol.py"))
    archive = "ouro-trace-native" if tag.startswith("ouro") else tag
    pinned = rep.HERE/"preflight"/archive/"dependencies.json"
    dep = read(pinned)
    from importlib.metadata import version
    for package, value in dep["versions"].items():
        check(version(package)==value, f"Version drift for {package}")
    if tag.startswith("inkling"):
        import os
        snapshot = Path(os.environ["INKLING_SNAPSHOT"])
        for name,key in dep["snapshot"].items():
            if not name.endswith(".safetensors"):
                check(sha(snapshot/name)==key, f"Unexpected Inkling file {name}")
        from experiments.peft_replication.inkling_recipe import transformers_sources
        check(transformers_sources()==dep["transformers_sources"], "Different Inkling installation")
        sources.extend(REPO/"experiments/trace-native-ce-seed11"/f"{name}.py"
                       for name in ("inkling_storage","packed_experts"))
    else:
        from importlib.util import find_spec
        lib = Path(find_spec("transformers").origin).parent
        for name, key in dep["transformers_sources"].items():
            check(sha(lib/name)==key, f"Unexpected Ouro dependency {name}")
    code = {str(f.relative_to(REPO)):sha(f) for f in sources}
    for name,key in code.items():
        if name in dep["sources"]:
            check(dep["sources"][name] == key, f"Original native code differs for {name}")
    return dict(recipe=recipe(tag), code=code, reference=sha(pinned))


@contextmanager
def training_model(tag):
    device()
    if tag.startswith("ouro"):
        # The two Ouro suites use the same official model and gradient checkpointing.
        backend = old.initialize(tag)
        validate_model(backend)
        backend.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        check(backend.model.is_gradient_checkpointing and
              all(block.gradient_checkpointing for block in backend.model.model.layers),
              "Missing native checkpointing")
        yield backend
    else:
        # Exactly the native training loader and TRACE vocabulary staging used for mixed.
        with inkling.session():
            yield driver.initialize(tag)


def train_data(tag, backend, count=None):
    rows = inputs(tag, "train")[:count]
    examples = [encoded(backend.tokenizer, col) for col in rows]
    check([[[len(e.ids),len(e.target_ids)] for e in col] for col in examples] ==
          lengths(tag)[:count], "Tokenization mismatch")
    return examples


def tensor_hash(x):
    check(x.is_floating_point() and torch.isfinite(x).all().item(), "Invalid factor")
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def fingerprints(weights, mixed):
    if mixed:
        return old.hashes(weights)
    out = {}
    for name, item in weights.items():
        check(item["subspace"] is None, "Training memory escaped into inference")
        out[name] = []
        for a,b in item["updates"]:
            check(a.dtype==b.dtype==torch.float32 and 0<a.shape[0]==b.shape[1]<=RANK,
                  "Invalid InfLoRA factor")
            out[name].append([tensor_hash(a),tensor_hash(b)])
    return out


def immutable(old_keys, new_keys):
    return (old_keys.keys()==new_keys.keys() and
            all(new_keys[name][:len(seq)] == seq for name,seq in old_keys.items()))


def rank_stats(layer):
    """Check the actual fixed direction after its FP32 storage cast."""
    a = layer.input_factor.double()
    r = a.shape[0]
    err = overlap = 0.
    if r:
        eye = torch.eye(r, device=a.device, dtype=a.dtype)
        err = (a@a.T-eye).abs().max().item()
        mem = layer.subspace
        if mem is not None and mem.vectors.numel():
            v = mem.vectors.to(a)
            projected = (a@v)@v.T
            forbidden = projected if mem.mode == "remove" else a-projected
            overlap = torch.linalg.vector_norm(forbidden,dim=1).max().item()
    check(err<2e-6 and overlap<2e-6, "Nonorthogonal or unprotected InfLoRA directions")
    return dict(rank=r,orth_error=err,protected_norm=overlap,input=tensor_hash(layer.input_factor))


def space_stats(cov, memory, threshold):
    v = memory.vectors
    width,size = v.shape
    check(v.dtype==cov.dtype==torch.float64 and size<=width//2, "DualGPM storage")
    energy = cov.trace().item()
    projected = ((cov@v)*v).sum().item() if size else 0.
    available = size if memory.mode=="retain" else width-size
    unprotected = projected if memory.mode=="retain" else energy-projected
    ratio = unprotected/energy if energy else 0.
    check(energy >= 0 and -1e-8<=ratio<=1-threshold+1e-8, "DualGPM coverage")
    return dict(mode=memory.mode, available=available, width=width,
                residual_energy=ratio, memory=tensor_hash(v))


class Learner:
    def __init__(self, tag, backend, mixed):
        self.tag, self.backend, self.mixed = tag,backend,mixed
        self.model, _, self.tasks, self.depth = settings(tag)
        self.cfg = recipe(tag)
        self.base = [(p,p._version) for p in backend.model.parameters()]
        self.bank = AdapterBank(backend, METHODS["lora" if mixed else "inflora"], self.depth, 2.)
        self.layers = self.bank.layers
        self.stage, self.opt, self.params = 0,None,[]
        check(len(self.layers)==(48 if self.model=="ouro" else 24) and
              all(k.endswith((".q_proj",".v_proj")) for k in self.layers), "Q/V manifest")
        check(mixed or all(type(layer) is InfLoRALinear for layer in self.layers.values()),
              "Expected static InfLoRA")
        self.check_base()

    def check_base(self):
        check(all(p._version==v and p.grad is None and not p.requires_grad for p,v in self.base),
              "Frozen base changed")

    def _optimizer(self):
        self.backend.model.train()
        self.params = [p for p in self.backend.model.parameters() if p.requires_grad]
        if self.mixed:
            expected = {id(p) for part in self.bank.parts() for p in part.branches[0].parameters()}
            total = 1572864 if self.model=="ouro" else 835584
        else:
            expected = {id(layer.output_factor) for layer in self.layers.values() if layer.active_rank}
            total = sum(v.base.out_features*v.active_rank for v in self.layers.values())
            if all(v.active_rank==RANK for v in self.layers.values()):
                check(total==(786432 if self.model=="ouro" else 393216), "Full rank output size")
        check(total and sum(p.numel() for p in self.params)==total and
              expected==set(map(id,self.params)) and all(p.dtype==torch.float32 for p in self.params),
              "Unexpected trainable parameters")
        self.opt = torch.optim.AdamW(self.params, lr=.0003 if self.mixed else LR, weight_decay=0., fused=True)
        return total

    def _collect(self, rows):
        check(not self.mixed and 0<len(rows)<=128, "Calibration cap")
        cov,count = self.bank.collect_inflora(rows,device="cuda",depth=self.depth,
                                             micro_batch=self.cfg["calibration_batch"])
        check(count==self.depth*sum(len(e.ids) for e in rows) and cov.keys()==self.layers.keys(),
              "Activation coverage")
        return cov,count

    def begin(self, rows=None):
        check(self.opt is None and (not self.mixed or self.stage==0), "Cannot reset an active optimizer")
        self.stage += 1
        torch.manual_seed(SEED*1009+self.stage)
        start = time.monotonic()
        if self.mixed:
            check(rows is None, "Mixed does not calibrate")
            self.bank.start_task(RANK)
            initial, = fingerprints(self.weights(),True)
            archive = "ouro-trace-native" if self.model=="ouro" else self.tag
            check(initial == read(rep.HERE/"preflight"/archive/"mixed.json")["initial"],
                  "Original mixed initialization differs")
            details = dict(initial=initial)
        else:
            cov,count = self._collect(rows)
            self.bank.start_task(RANK,covariances=cov)
            del cov
            check(all(not v.active_rank or not torch.count_nonzero(v.output_factor).item()
                      for v in self.layers.values()), "B was not initialized to zero")
            details = dict(rows=len(rows),inputs=count,projections={k:rank_stats(v) for k,v in self.layers.items()})
            self._host_memory()
        details.update(parameters=self._optimizer(),seconds=time.monotonic()-start)
        return details

    def _host_memory(self):
        # No subspace participates in teacher forcing. Avoid keeping large FP64
        # matrices resident next to the 2,048-token Inkling activations.
        for v in self.layers.values():
            if v.subspace is not None:
                v.subspace = Subspace(v.subspace.vectors.cpu(),v.subspace.mode)

    def step(self, rows):
        count = sum(len(e.target_ids) for e in rows)
        self.opt.zero_grad(set_to_none=True)
        losses = []
        for part in microbatches(rows,self.cfg["micro_rows"],self.cfg["microbatch_tokens"]):
            batch = pack_examples(part,self.backend.tokenizer.pad_token_id,"cuda")
            with _autocast(self.bank,"cuda"):
                loss,aux = readout_losses(self.backend,batch,self.depth,0.)
            check(aux is None, "Unexpected auxiliary loss")
            (loss/count).backward()
            losses.append(loss.detach())
            del loss
        check(all(p.grad is not None for p in self.params), "Missing gradient")
        norm = torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
        self.opt.step()
        ce = float(torch.stack(losses).sum())/count
        check(math.isfinite(ce) and ce>=0, "Invalid task CE")
        return dict(ce=ce,norm=float(norm),tokens=count,micro=len(losses))

    def finish(self, rows):
        check(not self.mixed and self.opt is not None, "Invalid InfLoRA boundary")
        start = time.monotonic()
        self.bank.finish_task()
        self.params,self.opt = [],None
        cov,count = self._collect(rows)
        threshold = energy_threshold(self.stage,len(self.tasks))
        self.bank.update_inflora_memory(cov,threshold)
        stats = {k:space_stats(cov[k],v.subspace,threshold) for k,v in self.layers.items()}
        del cov
        self._host_memory()
        self.check_base()
        return dict(rows=len(rows),inputs=count,threshold=threshold,projections=stats,
                    seconds=time.monotonic()-start)

    def weights(self):
        if self.mixed:
            return factors(self.bank)
        return {k:dict(updates=v.updates,subspace=None) for k,v in self.layers.items()}

    def snapshot(self):
        self.check_base()
        active, memory = {},{}
        if not self.mixed:
            for name,v in self.layers.items():
                if v.subspace is not None:
                    memory[name] = v.subspace.export()
                if self.opt is not None:
                    active[name] = (v.input_factor.cpu(),None if not v.active_rank else
                                    v.output_factor.detach().cpu())
        return dict(stage=self.stage,weights=self.weights(),memory=memory,active=active,
                    optimizer=None if self.opt is None else self.opt.state_dict(),
                    cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())

    @torch.no_grad()
    def restore(self, state):
        self.stage = state["stage"]
        active = state["optimizer"] is not None
        self.bank.restore(state["weights"])
        if self.mixed:
            check(active and self.stage==1 and not state["memory"] and not state["active"], "Mixed state")
            for p in self.bank.parts():
                p.branches[0].requires_grad_(True)
        else:
            check(set(state["memory"])==(set(self.layers) if self.stage>int(active) else set()) and
                  set(state["active"])==(set(self.layers) if active else set()), "InfLoRA restart shape")
            for name,v in self.layers.items():
                if name in state["memory"]:
                    v.subspace = Subspace.restore(state["memory"][name],"cpu")
                if active:
                    a,b = state["active"][name]
                    v.start_task(a)
                    if b is not None:
                        v.output_factor.copy_(b)
                    check(bool(v.active_rank)==(b is not None), "Lost output")
        if active:
            self._optimizer()
            self.opt.load_state_dict(state["optimizer"])
        else:
            self.opt,self.params=None,[]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        self.check_base()

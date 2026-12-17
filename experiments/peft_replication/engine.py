"""Training primitives shared by pilots and the full runs. No changes to upstream loaders."""
from contextlib import nullcontext
import hashlib
from importlib import import_module
import math
import os
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.ouro_crg_full_sft.common import log, verify_model
from experiments.ouro_crg_full_sft.model import encoded, load
from experiments.ouro_peft_order.train import factors
from experiments.ouro_peft_scaling.stable import principal
from looplora import fisher
from looplora.shared_fisher import calibrate_shared
from looplora.training import AdapterBank, METHODS, _autocast, microbatches, pack_examples, readout_losses
from .protocol import SEED, check, inputs, lengths, settings


def initialize(tag):
    import transformers
    check(os.environ['CUDA_VISIBLE_DEVICES'] in tuple('01234567') and torch.cuda.device_count() == 1,
          "Expected one allocated physical device 0–7")
    check(os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID', "PCI device order")
    check(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', "cuBLAS workspace")
    check(str(torch.__version__) == '2.14.0+cu130', "Unexpected PyTorch")
    ouro = tag.startswith("ouro")
    check(transformers.__version__ == ('4.57.6' if ouro else '5.25.1'), "Unexpected Transformers")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    if ouro:
        verify_model()
        backend = load(4, training=False)
    else:
        storage = import_module("experiments.trace-native-ce-seed11.inkling_storage")
        backend, _ = storage.load_packed(Path(os.environ["INKLING_SNAPSHOT"]), Path(os.environ["REP_CACHE"]),
                                         'cuda', torch.bfloat16, checkpointing=True)
    return backend


def train_data(tag, backend):
    data = [encoded(backend.tokenizer, examples) for examples in inputs(tag, 'train')]
    check([[[len(x.ids),len(x.target_ids)] for x in col] for col in data] == lengths(tag),
          "Encoded lengths differ from the independent baseline")
    return data


def hashes(state):
    count = len(next(iter(state.values()))["all"]["branches"])
    hs = [hashlib.sha256() for _ in range(count)]
    check(count and len(state) in (24,48), "Branch count or target manifest")
    for name, layer in sorted(state.items()):
        check(set(layer) == {"all"}, "Unexpected slice")
        for h, pair in zip(hs, layer["all"]["branches"],strict=True):
            h.update(name.encode())
            check(pair['a'].shape[0] == pair['b'].shape[1] == 8, "Adapter rank")
            for k in ('a','b'):
                w = pair[k].contiguous()
                check(w.dtype == torch.float32 and torch.isfinite(w).all(), "Factor type or nonfinite")
                h.update(w.numpy().tobytes())
    return [h.hexdigest() for h in hs]


def history(bank):
    return [[x.detach().cpu().clone() for x in getattr(p, 'history', [])] for p in bank.parts()]


class Engine:
    def __init__(self, tag, mixed, backend):
        self.tag, self.mixed, self.backend = tag, mixed, backend
        self.model, self.bench, self.tasks, self.depth = settings(tag)
        self.base = [(p, p._version) for p in backend.model.parameters()]
        self.bank = AdapterBank(backend, METHODS["lora" if mixed else "shared_fisher_lora"], self.depth, 2.)
        self.fast = None
        if self.model == 'ouro':
            from .ouro import PackedOuro
            self.fast = PackedOuro(backend)
        self.stage, self.opt, self.params = 0, None, []
        self.cal_batch = 4 if self.model == 'ouro' else 1
        self.readouts = [2,2,3,3,4,4] if self.model == 'ouro' else [2,2,2,3,3,3]

    def check_base(self):
        check(all(p._version == v and not p.requires_grad and p.grad is None for p,v in self.base),
              "Frozen model modified")

    def activate(self):
        self.stage += 1
        torch.manual_seed(SEED*1009+self.stage)
        self.bank.start_task(8)
        self.optimizer()
        return hashes(factors(self.bank))[-1]

    def optimizer(self):
        self.backend.model.train()
        self.params = [p for p in self.backend.model.parameters() if p.requires_grad]
        actual = {id(p) for part in self.bank.parts() for p in part.branches[-1].parameters()}
        expected = (96,1572864) if self.model == 'ouro' else (48,835584)
        check(actual == {id(p) for p in self.params} and
              (len(self.params), sum(p.numel() for p in self.params)) == expected
              and all(p.dtype == torch.float32 for p in self.params), "Unexpected trainable parameters")
        self.opt = torch.optim.AdamW(self.params,lr=3.e-4,weight_decay=0.,fused=True)

    def update(self, examples):
        check(self.opt is not None, "No active optimizer")
        n = sum(len(ex.target_ids) for ex in examples)
        self.opt.zero_grad(set_to_none=True)
        pieces = (self.fast.pieces(examples) if self.fast is not None else
                  microbatches(examples, 16 if self.bench=='crg' else 8, 2080))
        losses = []
        for group in pieces:
            if self.fast is not None:
                ce = self.fast.loss(group)
            else:
                batch = pack_examples(group, self.backend.tokenizer.pad_token_id, 'cuda')
                with _autocast(self.bank, 'cuda'):
                    ce = readout_losses(self.backend, batch, self.depth, 0.)[0]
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
        norm = torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
        self.opt.step()
        ce = float(torch.stack(losses).sum()) / n
        check(math.isfinite(ce) and math.isfinite(penalty), "Non-finite objective")
        return dict(ce=ce, tokens=n, norm=float(norm), reg=penalty, micro=len(losses))

    def calibrate(self, examples):
        check(not self.mixed and 0 < len(examples) <= 128, "Calibration rows")
        self.bank.finish_task()
        self.opt, self.params = None, []
        original = fisher._principal_rows
        retries = []
        def note(rows, value, report):
            retries.append(report)
            log("recovered_eigensolver", stage=self.stage, **report)
        def guarded(rows, rank):
            return principal(original, rows, rank, note)
        ctx = (patch.object(self.backend, 'hidden', self.fast.calibration_hidden)
               if self.fast is not None else nullcontext())
        with ctx, patch.object(fisher, "_principal_rows", guarded):
            info = calibrate_shared(self.bank, examples, device="cuda", depth=self.depth,
                                    seed=SEED*1009+self.stage+7, micro_batch=self.cal_batch, width=8,
                                    sketch_rank=24, readout_depths=self.readouts)
        check(info["rank"] == 24 and info["tokens"] == sum(len(e.target_ids) for e in examples)
              and all(len(p.history)==self.stage for p in self.bank.parts()), "Invalid calibration")
        info.update(rows=len(examples), micro=math.ceil(len(examples)/self.cal_batch), retries=retries)
        return info

    def snapshot(self):
        self.check_base()
        return dict(weights=factors(self.bank), history=history(self.bank), stage=self.stage,
                    optimizer=self.opt.state_dict() if self.opt is not None else None,
                    cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())

    def restore(self, state):
        self.stage = state['stage']
        active = state['optimizer'] is not None
        previous = 0 if self.mixed else self.stage-int(active)
        payload = {k:{'all':dict(v['all'], history=[])} for k,v in state['weights'].items()}
        self.bank.restore(payload)
        for p, hist in zip(self.bank.parts(), state['history'],strict=True):
            check(len(p.branches)==self.stage and len(hist)==previous, "Missing history")
            if not self.mixed:
                p._active = active
                check(all(c.shape == (p.in_features,24) and torch.isfinite(c).all() for c in hist),
                      "Damaged Fisher summary")
                p.history = [c.to(p._anchor) for c in hist]
            p.branches[-1].requires_grad_(active)
        if active:
            self.optimizer()
            self.opt.load_state_dict(state['optimizer'])
        else:
            self.opt, self.params = None, []
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['cuda'])
        check(hashes(factors(self.bank)) == hashes(state['weights']), "Factor restore")

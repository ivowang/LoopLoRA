"""Disposable gradient, recovery, saturation and memory tests on the real backend."""
import argparse
import json
import math
import time

import torch
from torch.nn import functional as F

from experiments.loop_correction.prefix import load_backend
from looplora.lgr import SplitAdam
from .model import Bank, loss_grad, capture, old_response
from .train import TAG, RETAIN, opening, curriculum, step, partition, root, write


class Direct:
    def __init__(self, w):
        self.w = w

    def write(self, index, depth, x):
        a, b = self.w[index]
        return F.linear(F.linear(x, a.to(x.dtype).view(-1, x.shape[-1])),
                        b.to(x.dtype).view(x.shape[-1], -1))


def direct(bank, w, rows):
    leaf = w.detach().requires_grad_()
    bank.calls = Direct(leaf)
    try:
        logits, labels = bank.logits(bank.pack(rows))
        ce = F.cross_entropy(logits.float(), labels, reduction='sum') / len(labels)
        grad, = torch.autograd.grad(ce, leaf)
        return grad.flatten(), float(ce.detach())
    finally:
        bank.calls = None


def compare(actual, ref, tol=1.e-4):
    err = float((actual - ref).norm() / ref.norm().clamp_min(1.e-12))
    if not math.isfinite(err) or err > tol:
        raise ValueError(f"Discrepant gradient {err:.6g}")
    return err


def emit(**info):
    print(json.dumps(info, allow_nan=False), flush=True)


def check(arm, stage, repeats):
    from experiments.inflora_scaling import engine
    with load_backend(TAG) as backend:
        engine.identity(TAG)
        data = engine.train_data(TAG, backend)
        stages, _, _ = curriculum(256000)
        groups = stages[stage-1]['groups']
        longest = max(groups, key=lambda rows: len(rows)*max(len(data[i][j].ids) for i,j in rows))
        rows = [data[i][j] for i,j in longest]
        old = [max(group, key=lambda r: len(r.ids)) for group in data[:stage-1]]
        bank = Bank(backend)
        history, _, _ = opening('fork' if stage == 9 else 'stream', 256000)
        bank.install(history)
        if len(bank.layers) != 48:
            raise ValueError("Wrong projection count")
        refs = capture(bank, old)
        backend.model.train()
        w = bank.start(stage)
        w[:, 1].normal_(std=.001)
        torch.cuda.reset_peak_memory_stats()
        ref, ce = direct(bank, w, rows)
        raw, actual = loss_grad(bank, w, rows, False, RETAIN)
        if abs(ce-actual)>1.e-5:
            raise ValueError("Wrong forward")
        err = compare(raw.sum((0, 1)), ref)
        save = raw.detach().clone()
        again, _ = loss_grad(bank, w, rows, False, 0)
        per_call = compare(again, save)
        del again, save, raw
        by_sample = None
        if arm == 'sample':
            raw, score = loss_grad(bank, w, rows, True, RETAIN)
            by_sample = compare(raw.sum((0, 1)), ref, .03)
            if abs(score-ce) > .001:
                raise ValueError("Different CE in grouped samples")
            del raw
        emit(arm=arm, stage=stage, ce=ce, gradient=err, calls=per_call, sample=by_sample,
             peak=torch.cuda.max_memory_allocated())
        rng = torch.Generator(device=w.device).manual_seed(435)
        vals = old_response(bank, w, old, refs, rng, RETAIN)
        vals2 = old_response(bank, w, old, refs, rng.manual_seed(435), 0)
        errs = [compare(v,o) for v,o in zip(vals,vals2,strict=True)]
        del vals, vals2
        torch.cuda.empty_cache()
        emit(risk_gradient=errs)
        opt = SplitAdam(1 if partition(arm)=='tied' else 4, w)
        info = []
        for ix in range(repeats):
            t0 = time.monotonic()
            if ix == 1:
                wc, oc, rc = w.clone(), SplitAdam(len(opt.m), w, opt.state()), rng.get_state()
            record = step(arm, bank, w, opt, rows, old, refs, rng, retain=RETAIN, check=ix < 2)
            elapsed = time.monotonic()-t0
            if ix == 1:
                second = step(arm, bank, wc, oc, rows, old, refs, torch.Generator(device=w.device).set_state(rc),
                              retain=RETAIN, check=True)
                if not torch.equal(wc, w) or second != record:
                    raise ArithmeticError("Failed exact optimizer replay")
            summary = {k:record[k] for k in ('ce','norm','radius','scale','gain','tied_gain','motion','conflict') if k in record}
            info.append(dict(ix=ix, seconds=elapsed, **summary))
            emit(**info[-1])
        write(root()/'preflight'/f'{arm}-{stage}.json', dict(arm=arm,stage=stage,steps=info,
              gradient=err,recompute=per_call,sample=by_sample,risk=errs,peak=torch.cuda.max_memory_allocated(),
              replay_exact=repeats>=2))
        emit(success=True, peak=torch.cuda.max_memory_allocated())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm')
    parser.add_argument('stage', type=int)
    parser.add_argument('--repeats', type=int, default=4)
    check(**vars(parser.parse_args()))

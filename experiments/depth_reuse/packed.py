"""Matched TRACE training using the locked, variable-length Ouro implementation.

Only the adapter lookup is occurrence-dependent. The archived packed attention,
normalization, projections, CE shifting and microbatch splitting are unchanged.
Calibration, snapshots and vLLM evaluation use the ordinary bank.
"""
import argparse
from itertools import accumulate
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from . import train


def check_root(root, tag):
    if 'packed' not in Path(root).resolve().name or tag != 'ouro-trace':
        raise ValueError("The packed TRACE cohort needs a dedicated packed root")


def occurrence(layer, index):
    """Frozen stage view referencing the live output Parameter, including during backward."""
    if not 0 <= index < 4 or layer.input_factor is None:
        raise ValueError('Expected an open InfLoRA branch')
    a = layer.input_factor
    if a.ndim == 3:
        a = a[index]
    b = layer.output_factor
    w = layer.merged_weight
    if w is None:
        w = layer.base.weight
    elif w.ndim == 3:
        w = w[index]
    if layer.base.bias is not None:
        raise ValueError("Packed Ouro Q/V requires bias-free linear layers")

    def update(x, _):
        if b is None:
            return x.new_zeros((*x.shape[:-1], w.shape[0]))
        return F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))

    return SimpleNamespace(base=SimpleNamespace(weight=w), parts={'all':update})


def build(e):
    from experiments.peft_replication import ouro
    if e.mixed:  # Native sequential LoRA uses exactly the frozen static adapter API.
        return ouro.PackedOuro(e.backend)

    class Phased(ouro.PackedOuro):
        def __init__(self):
            super().__init__(e.backend)
            self.by_depth = []
            for d in range(4):
                view = []
                for m, (qk, gu) in zip(self.layers, self.weights, strict=True):
                    a = m.self_attn
                    q = occurrence(a.q_proj, d)
                    v = occurrence(a.v_proj, d)
                    if a.q_proj.merged_weight is not None:
                        if d and a.q_proj.merged_weight.ndim == 2:
                            qk = self.by_depth[0][len(view)][1][0]
                        else:
                            qk = torch.cat([q.base.weight, a.k_proj.weight])
                    attn = SimpleNamespace(q_proj=q, v_proj=v, o_proj=a.o_proj)
                    lay = SimpleNamespace(self_attn=attn, mlp=m.mlp,
                        input_layernorm=m.input_layernorm, input_layernorm_2=m.input_layernorm_2,
                        post_attention_layernorm=m.post_attention_layernorm,
                        post_attention_layernorm_2=m.post_attention_layernorm_2)
                    view.append((lay,(qk,gu)))
                self.by_depth.append(view)
            self.weights = None

        def forward(self, ids, lengths, depth):
            offsets = [0, *accumulate(lengths)]
            if (depth != 4 or offsets[-1] != len(ids) or len(ids)>3840 or
                    min(lengths)<1 or max(lengths)>2048):
                raise ValueError('Wrong packed microbatch')
            pos = torch.tensor([i for s in lengths for i in range(s)],device=ids.device)
            cu = torch.tensor(offsets,device=ids.device,dtype=torch.int32)
            h = self.inner.embed_tokens(ids)
            args = (self.cos[pos],self.sin[pos],cu,max(lengths))
            for view in self.by_depth:
                for layer, weights in view:
                    h = ouro._block(h,layer,weights,*args)
                h = ouro._Norm.apply(h,self.inner.norm.weight)
            return h

    return Phased()


def packed_step(e, rows, trainer):
    if trainer is not None:
        raise ValueError("Unexpected additional optimizer")
    # Rebuild on task transition and optimizer restoration. Never reuse an
    # active output factor from an earlier task.
    if getattr(e, '_packed_stage', None) != e.stage:
        e._packed = None
        e._packed = build(e)
        e._packed_stage = e.stage
    before = torch.nn.utils.parameters_to_vector(e.params).detach()
    n = sum(len(row.target_ids) for row in rows)
    losses = []
    e.opt.zero_grad(set_to_none=True)
    for part in e._packed.pieces(rows):
        loss = e._packed.loss(part)
        (loss/n).backward()
        losses.append(loss.detach())
    if any(x.grad is None for x in e.params):
        raise ValueError('Missing trainable parameter')
    norm = torch.nn.utils.clip_grad_norm_(e.params, 1., error_if_nonfinite=True)
    e.opt.step()
    ce = float(torch.stack(losses).sum())/n
    if not math.isfinite(ce) or ce<0:
        raise ValueError('Invalid CE')
    with torch.no_grad():
        motion = (torch.nn.utils.parameters_to_vector(e.params)-before).norm()
    return dict(ce=ce,norm=float(norm),tokens=n,micro=len(losses),motion=float(motion))


def run(tag, arm, budget, pause, inspect):
    from experiments.peft_replication import ouro
    check_root(os.environ['DEPTH_REUSE_ROOT'],tag)
    native = train.manifest

    def info(*args):
        cfg = native(*args)
        cfg['compute'] = 'packed'
        cfg['sources']['experiments/depth_reuse/packed.py'] = train.sha(Path(__file__))
        cfg['packed_source'] = train.sha(Path(ouro.__file__))
        return cfg

    # Scope dispatch to this single training process. Retain the source hash
    # of the frozen native runner for all already launched and resumed runs.
    with patch.object(train,'native_step',packed_step), patch.object(train,'manifest',info):
        train.run(tag,arm,budget,pause,inspect)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tag',choices=['ouro-trace'])
    parser.add_argument('arm',choices=train.ARMS)
    parser.add_argument('--budget',type=int,choices=[128000,256000],default=256000)
    parser.add_argument('--pause',type=int,default=0)
    parser.add_argument('--inspect',action='store_true')
    run(**vars(parser.parse_args()))

"""Isolate BF16 differences on the first mixed batch without a single update."""
from contextlib import ExitStack
from itertools import accumulate
from unittest.mock import patch
import torch
import torch.nn.functional as F
from experiments.ouro_crg_full_sft.common import log, write
from looplora.training import pack_examples, readout_losses
from . import ouro
from .engine import Engine, initialize, train_data
from .precision import compare
from .protocol import plan, root, check


def torch_norm(x, weight):
    v = x.float()
    v = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1.e-6)
    return weight * v.to(x.dtype)


def flash(lengths, flat):
    """Remove only right padding / final EOS when calling attention.

    Run inside HF's SDPA interface, with all Q/K/V and rotary computation
    still performed by the native implementation.
    """
    cu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device='cuda')
    longest = max(lengths)

    def forward(q, k, v, attn_mask=None, dropout_p=0., is_causal=False, scale=None, **kwargs):
        check(q.shape == k.shape == v.shape and q.shape[1::2] == (16, 128)
              and dropout_p == 0 and (scale is None or abs(scale - 128**-.5) < 1.e-9),
              'Unexpected SDPA configuration')

        def remove_padding(tensor):
            rows = tensor.transpose(1, 2)
            if flat:
                return rows.squeeze(0).contiguous()
            return torch.cat([r[:n] for r, n in zip(rows, lengths, strict=True)]).contiguous()

        packed = ouro.varlen_attn(*(remove_padding(t) for t in (q, k, v)), cu, cu, longest, longest,
                                  window_size=(-1, 0))
        if flat:
            return packed[None].transpose(1, 2)
        buf = torch.nn.utils.rnn.pad_sequence(packed.split(lengths), batch_first=True)
        return F.pad(buf, (0, 0, 0, 0, 0, 1)).transpose(1, 2)
    return forward


def native_block(x, layer, weights, cs, sn, cu, longest):
    return layer(x[None], attention_mask=None, position_embeddings=(cs[None], sn[None]), current_ut=0)[0]


def inspect():
    tag = 'ouro-trace'
    backend = initialize(tag)
    backend.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    data = train_data(tag, backend)
    e = Engine(tag, True, backend)
    e.activate()
    batch = plan(tag, "mixed").batches[0]
    group = [data[t][j] for t, j in batch]
    n = sum(len(ex.target_ids) for ex in group)
    versions = ('hf', 'hf_varlen', 'flat_hf', 'torch_norm', 'production')
    scores, gradients = {}, {}
    for version in versions:
        e.opt.zero_grad(set_to_none=True)
        scores[version], gradients[version] = [], []
        previous = None
        for piece in e.fast.pieces(group):
            lengths = [len(ex.ids)-1 for ex in piece]
            with ExitStack() as work:
                if version in ('hf_varlen', 'flat_hf'):
                    work.enter_context(patch.object(F, 'scaled_dot_product_attention',
                                                    flash(lengths, version == 'flat_hf')))
                if version in ('flat_hf', 'torch_norm'):
                    work.enter_context(patch.object(ouro._Norm, 'apply', torch_norm))
                if version == 'flat_hf':
                    work.enter_context(patch.object(ouro, '_block', native_block))
                if version in ('hf', 'hf_varlen'):
                    b = pack_examples(piece, backend.tokenizer.pad_token_id, 'cuda')
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        loss = readout_losses(backend, b, 4, 0.)[0] / n
                else:
                    loss = e.fast.loss(piece) / n
                loss.backward()
            grads = torch.cat([v.grad.flatten() for v in e.params]).detach().cpu()
            gradients[version].append(grads if previous is None else grads - previous)
            previous = grads
            scores[version].append(loss.item())
        gradients[version].append(previous)
        log("tested", variant=version, ce=sum(scores[version]))

    out = dict(batch=batch, tokens=n, loss_by_piece=scores, ce={k: sum(v) for k, v in scores.items()},
               norms={k: [float(x.double().norm()) for x in v] for k, v in gradients.items()})
    out['grad'] = {f'{a}_to_{b}': [compare(x, y) for x, y in zip(gradients[a], gradients[b], strict=True)]
                   for i, a in enumerate(versions) for b in versions[i+1:]}
    out['pieces'] = [[len(ex.ids)-1 for ex in piece] for piece in e.fast.pieces(group)]
    write(root()/'diagnostics'/tag/'mixed-1.json', out)
    log("complete", cosine={k: v[-1]['cosine'] for k, v in out['grad'].items()})


if __name__ == '__main__':
    inspect()

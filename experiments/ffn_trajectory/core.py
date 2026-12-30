"""A four-coordinate readout per SwiGLU channel, with task-boundary statistics."""
from random import Random

import numpy as np
import torch


def split(stage, keys, cal):
    """Keep the published 128 training indices and never reuse a prompt in a probe."""
    if len(cal) != 128 or not set(cal) <= set(range(len(keys))):
        raise ValueError("Invalid Fisher calibration")
    seen = {keys[i] for i in cal}
    if len(seen) != len(cal):
        raise ValueError("Overlapping calibration prompts")
    pool = [i for i, key in enumerate(keys) if key not in seen]
    if not pool:
        raise ValueError("No independent training probes")
    return list(cal[:64]), list(cal[64:]), Random(101000 + stage).sample(pool, min(64, len(pool)))


def past(lengths, device="cpu"):
    """Pick earlier positions with replacement, never padding, later tokens or other rows."""
    if not lengths or min(lengths) < 1 or max(lengths)>2048:
        raise ValueError('Invalid independent sequence lengths')
    n = 2048  # Do not let the longest other example change this prefix.
    shifts = np.random.default_rng(101).integers(0, np.maximum(1, np.arange(n)), size=(3, n))
    offsets = np.cumsum([0, *lengths])
    return torch.tensor(np.concatenate([shifts[:, :l]+i for i,l in zip(offsets,lengths)],axis=1),
                        dtype=torch.long, device=device)


def accumulate(dest, z, dy):
    # z [D,T,J], dy [T,H]. Storage may be strided [J,H,D] with contiguous hidden axis.
    for i, x in enumerate(z):
        dest[:, :, i].addmm_(x.float().T, dy.float())


def moments(z):
    """Unnormalized 4-vector outer products, retaining correlations across calls."""
    x = z.float().permute(2, 0, 1)
    return x @ x.mT


def metric(old, new):
    ridge = (old+new).diagonal(dim1=-2,dim2=-1).sum(-1)*(.01/8)+1e-12
    return old + ridge[:,None,None]*torch.eye(4,device=old.device,dtype=old.dtype)


def energy(v, cost):
    return ((v.square().mean(-1)*cost).sum(-1)).sqrt()


def solve(sym, k):
    """One CPU double-precision 4x4 generalized eigensystem per channel."""
    h, c = sym.cpu().double().numpy(), k.cpu().double().numpy()
    li = np.linalg.inv(np.linalg.cholesky(c))
    r = li @ h @ li.transpose(0,2,1)
    _, q = np.linalg.eigh((r+r.transpose(0,2,1))*0.5)
    a = (li.transpose(0,2,1) @ q[:,:,-1:]).squeeze(-1)
    sign = np.where(a[np.arange(len(a)),np.abs(a).argmax(1)] < 0, -1., 1.)
    return torch.as_tensor(a*sign[:,None],device=sym.device,dtype=sym.dtype)


def quadratic(h, a):
    return ((h @ a.unsqueeze(-1)).squeeze(-1)*a).sum(-1)


@torch.no_grad()
def choose(ga, gb, ta, tb, old, new, modes):
    """ga, gb are gradients of the respective token means [J,H,D]."""
    if ga.shape != gb.shape or ga.ndim != 3 or ga.shape[-1] != 4 or min(ta,tb)<=0:
        raise ValueError("Incompatible calibration gradients")
    base = ga.mT @ gb
    h = (base+base.mT)/2
    k = metric(old, new)
    if not torch.isfinite(h).all() or not torch.isfinite(k).all():
        raise ValueError("Nonfinite calibration")
    result = {}
    names = [*modes, 'matched'] if 'trajectory' in modes else modes
    for mode in names:
        if mode in ('final','matched'):
            a = h.new_tensor([0.,0.,0.,1.]).expand(len(h),4)
        elif mode == 'mean':
            a = h.new_full((len(h),4), .25)
        elif mode in ('trajectory','shuffled'):
            a = solve(h, k)
        else:
            raise ValueError(mode)
        # Stabilize homogeneous scaling before comparing RMS across channels.
        a = a/a.norm(dim=1,keepdim=True)
        second = quadratic(new, a)
        score = quadratic(h,a)/quadratic(k,a)
        score[second <= 1.e-14] = -torch.inf
        idx = (result['trajectory']['idx'] if mode=='matched' else
               torch.argsort(score, descending=True, stable=True)[:4])
        if not torch.isfinite(score[idx]).all() or torch.any(second[idx]<=1.e-14):
            raise ValueError("Degenerate selected channel")
        a = a[idx] / second[idx,None].sqrt()
        cost = quadratic(k[idx], a)
        avg = (ga[idx]*ta+gb[idx]*tb)/(ta+tb)
        step = -(avg @ a.unsqueeze(-1)).squeeze(-1)/cost[:,None]
        norm = energy(step, cost)
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError("Zero proposed update")
        result[mode] = dict(idx=idx, a=a, cost=cost, scores=score[idx],
                            positive=(score>0).sum(), step=step/norm)
    return result


def combine(x, a):
    return (x.float()*a.T.unsqueeze(1)).sum(0)


def write(y, x, a, v, scale):
    """FP32 read, FP32 projection, one cast at addition. x is [depth,token,slot]."""
    with torch.autocast(device_type=y.device.type, enabled=False):
        delta = (combine(x,a) @ v) * scale
        return y + delta.reshape(y.shape).to(y.dtype)

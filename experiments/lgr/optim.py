"""Constrained local update and matched collapsed-direction comparisons."""
import numpy as np
import torch

from looplora.lgr import project_response
from looplora.lgr_solve import solve


def geometry(rows):
    gram = rows.double() @ rows.double().mT
    norm = gram.diag().clamp_min(0).sqrt()
    scale = torch.outer(norm, norm).clamp_min(1.e-70)
    corr = (gram / scale).cpu().numpy()
    eig = np.linalg.eigvalsh(corr).clip(min=0)
    rank = eig.sum()**2 / max(1.e-60, eig @ eig)
    return dict(cos=corr.tolist(), effective_rank=float(rank), magnitude=norm.tolist())


def paired_grams(projected, diag, *, sum_first=False):
    # Collapse before the Gram product to avoid cancellation in 1'K1.
    calls = projected if diag else projected.sum(1, keepdim=True)
    first = calls[:, :, 0] if sum_first else calls[:, :, :-1].sum(-1)
    tied = torch.stack((first, calls[:, :, -1]), -1)
    return calls.mT @ calls, tied.mT @ tied


def candidate(steps, g, cost, history, probe, eps, diag):
    """Step columns are per-source Adam proposals and a common restoration direction."""
    # Use the physical sum as the *first* column so that whitening cannot
    # discard the tied candidate when the individual proposals nearly cancel.
    parts = steps.double()
    total = parts.sum(0)
    r = total.norm()
    repair = -history.sum((0, 1))
    extra = repair.double() * (r / repair.double().norm().clamp_min(1.e-30))
    u = torch.cat((total[None], parts[:-1], extra[None]))
    h, projected = project_response(u, history, probe)
    j, j0 = paired_grams(projected, False, sum_first=True)
    s, s0 = paired_grams(projected, True, sum_first=True)
    v = u.double()
    gram, gain = v @ v.T, -(v @ g.double())
    gram, gain, h, j, s, cost = [a.cpu().numpy() for a in (gram, gain, h, j, s, cost.double())]
    radius = float(r)
    allowed = np.maximum(eps - cost, 0.)
    mat = s if diag else j
    proposal = np.eye(len(u))[0]
    collapsed = np.eye(len(u))[:, [0,-1]]
    fallback = False
    try:
        a0 = solve(collapsed.T @ gram @ collapsed, gain @ collapsed, h @ collapsed,
                   (s0 if diag else j0).cpu().numpy(), allowed, radius)
        tied = collapsed @ a0
    except ArithmeticError:
        fallback = True
        tied = np.zeros(len(u))
    coeff = tied
    if len(steps) > 1:
        try:
            trial = solve(gram, gain, h, mat, allowed, radius)
            if gain @ trial > gain @ tied:
                coeff = trial
        except ArithmeticError:
            fallback = True
    pred = h @ coeff + (mat @ coeff) @ coeff
    raw = h @ proposal + (mat @ proposal) @ proposal
    joint, separate = (j @ coeff) @ coeff, (s @ coeff) @ coeff
    alpha = np.r_[coeff[0]+coeff[1:-1],coeff[0],coeff[-1]]
    data = dict(alpha=alpha.tolist(), radius=radius, gain=float(gain @ coeff),
                solver_fallback=int(fallback),
                tied_gain=float(gain @ tied), raw_gain=float(gain @ proposal),
                conflict=int((raw > allowed).any()), risk=cost.tolist(), predicted=(cost+pred).tolist(),
                over=int((cost > eps).sum()), joint=joint.tolist(), separate=separate.tolist(),
                raw_joint=((j @ proposal) @ proposal).tolist(),
                raw_separate=((s @ proposal) @ proposal).tolist(),
                slack_min=float((allowed - pred).min()))
    if not np.isfinite(pred).all() or data["slack_min"] < -1.e-6:
        raise ArithmeticError("Non-finite or infeasible solution")
    move = torch.as_tensor(coeff, device=v.device) @ v
    if move.norm() > radius * (1. + 1.e-6):
        raise ArithmeticError("Outside Adam step budget")
    return move.float(), data

"""Rotate an Adam step in a subspace, preserving its norm and linearized task gain."""
import math
import numpy as np
import torch


@torch.no_grad()
def directions(m, raw, norm, v, step, lr):
    """Use the original fused AdamW second moment, clipping and bias correction."""
    if step <= 0 or m.shape != raw.shape or v.shape != raw.shape[1:]:
        raise ValueError('Invalid Adam moment layout')
    m.lerp_(raw * min(1., 1./(float(norm)+1.e-6)), .1)
    denom = (v / (1.-.999**step)).sqrt_().add_(1.e-8)
    # The physical step may differ from this sum by FP32 rounding. Keep the
    # primitive directions independent of the actual write to preserve rank.
    return (m * (-lr/(1.-.9**step))/denom).double()


def sphere(p, a, K):
    """KKT global optimum of 2 a.(z-p)+(z-p)^T K(z-p), |z|=|p|."""
    radius = np.linalg.norm(p)
    if not radius:
        return p.copy()
    if len(p)==1:
        return -p if (p@K@p-a@p)<0 else p.copy()
    # Unit sphere coordinates. Solve at the lower eigenvalue limit first.
    values, E = np.linalg.eigh((K+K.T)*.5)
    rhs = E.T @ (K@p-a) / radius
    gap = values-values[0]
    scale = max(np.linalg.norm(rhs), np.max(gap), 1e-100)
    gap, rhs = gap/scale, rhs/scale
    free = gap < 1e-13
    z = np.divide(rhs,gap,out=np.zeros_like(rhs),where=~free)
    if np.linalg.norm(rhs[free])<1e-13 and z@z<=1:
        axis = (E.T@p)[free]
        if np.linalg.norm(axis)<1e-13*radius:
            axis[:] = 0.
            axis[0] = 1.
        z[free] = axis * math.sqrt(max(0.,1.-z@z))/np.linalg.norm(axis)
        mu = 0.
    else:
        lo,hi = 0.,np.linalg.norm(rhs)
        for _ in range(72):
            mid=(lo+hi)*.5
            z=rhs/(gap+mid)
            if z@z>1:
                lo=mid
            else:
                hi=mid
        mu=hi
        z=rhs/(gap+mu)
    if not (abs(z@z-1)<1e-7 and np.linalg.norm((gap+mu)*z-rhs)<1e-7 and mu>=0.):
        raise ArithmeticError('Uncertified sphere solution')
    return (E@z)*radius


def frame(gram):
    """Whiten a small Gram matrix of [s, g, candidate columns...] and remove g."""
    small=gram[2:,2:]
    lengths=np.sqrt(np.maximum(np.diag(small),0.))
    scale=np.divide(1.,lengths,out=np.zeros_like(lengths),where=lengths>0)
    val,V=np.linalg.eigh(small*scale[:,None]*scale[None,:])
    keep=val>max(0.,val.max()*1e-11)
    B=scale[:,None]*V[:,keep]/np.sqrt(val[keep])
    n=B.T@gram[2:,1]
    if np.linalg.norm(n)>1e-12*np.sqrt(gram[1,1]):
        B=B@np.linalg.svd(n[None,:],full_matrices=True)[2][1:].T
    if len(B.T) and (np.max(abs(B.T@small@B-np.eye(B.shape[1])))>1e-5
                     or np.linalg.norm(B.T@gram[2:,1])>1e-7*np.sqrt(gram[1,1])):
        raise ArithmeticError('Unstable subspace')
    return B, B.T@gram[2:,0]


@torch.no_grad()
def rotate(x,y,g,u,response):
    """Optimize at the native FP32 proposal y. None for u means full-space control."""
    s=y-x
    if u is None:
        # The full-space control plane is span(Proj_g⊥ s, Proj_g⊥ t).
        u=torch.stack((s,g,response.gradient(y)))
    shape=y.shape
    cols=torch.cat((s[None],g[None],u),dim=0).flatten(1).double()
    gram=(cols@cols.T).cpu().numpy()
    if not np.isfinite(gram[:2,:2]).all():
        raise FloatingPointError('Non-finite native proposal')
    radius=math.sqrt(gram[0,0])
    stat=dict(accepted=False,motion=radius,radius=radius,gain=float(-gram[0,1]),
              dim=0,movable=0.,tangent=0.,change=0.,shift=0.,norm_error=0.,gain_error=0.)

    def reject(why):
        return y,dict(stat,reason=why)

    if gram[0,1]>=0 or radius==0:
        return reject('non_descent')
    if not np.isfinite(gram).all():
        return reject('numerics')
    if len(u)<2:
        return reject('no_space')
    try:
        B,p=frame(gram)
        rho=np.linalg.norm(p)
        stat.update(dim=len(p),movable=float(rho/radius))
        if not len(p) or rho<1e-8*radius:
            return reject('no_space')
        E=(torch.as_tensor(B.T,device=y.device)@cols[2:]).to(y.dtype).reshape(len(p),*shape)
        linear,curvature=response.quadratic(y,E)
        co=torch.cat((linear[:,None],curvature),1).double().cpu().numpy()
        if not np.isfinite(co).all():
            return reject('numerics')
        a,K=co[:,0],co[:,1:]
        stat['tangent']=float(2*rho*np.linalg.norm(a-(a@p/rho**2)*p))
        z=sphere(p,a,K)
    except (np.linalg.LinAlgError,ArithmeticError):
        return reject('numerics')
    proposal=y+(y.new_tensor(z-p)@E.flatten(1)).reshape(shape)
    delta=proposal-y
    change=response.change(y,delta)
    # Check the actually rounded step. Normalize the gain error by |g| |s|
    # so a nearly orthogonal native gain does not force a spurious rejection.
    actual=(proposal-x).flatten().double()
    out=torch.stack((actual@actual,actual@cols[1],change.double(),delta.double().square().sum()))
    r2,dot,score,d2=out.tolist()
    if not all(map(math.isfinite,(r2,dot,score,d2))):
        return reject('numerics')
    length=math.sqrt(r2)
    err=abs(length/radius-1.)
    gain_err=abs(dot-gram[0,1])/(radius*math.sqrt(gram[1,1]))
    stat.update(proposed_change=score,proposed_shift=math.sqrt(d2)/radius,
                proposed_norm_error=err,proposed_gain_error=gain_err)
    if score>=0:
        return reject('proxy')
    if max(err,gain_err)>1e-5 or dot>=0:
        return reject('constraint')
    return proposal,dict(stat,reason='accepted',accepted=True,motion=length,change=score,
                         norm_error=err,gain_error=gain_err,shift=math.sqrt(d2)/radius)

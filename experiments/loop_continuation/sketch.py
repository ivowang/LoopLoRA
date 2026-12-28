"""Directional auditing and streaming low-rank sketches in effective Q/V coordinates."""
from dataclasses import dataclass
import math

import numpy as np
import torch

from . import lowrank, risk


class Directions:
    """Offline oracle. Deduplicate the common InfLoRA basis across checkpoint directions."""
    def __init__(self, keys, states, width, device, dtype=torch.float32):
        self.p, self.d, self.m = len(keys), width, len(states)
        self.device, self.dtype = device, dtype
        groups = []
        for key in keys:
            pieces = {}
            for idx, state in enumerate(states):
                for a, b in state[key]["updates"]:
                    pair = (a.detach().numpy().tobytes(), b.detach().numpy().tobytes())
                    if pair not in pieces:
                        pieces[pair] = (a, b, [])
                    pieces[pair][-1].append(idx)
            groups.append(list(pieces.values()))
        features = max(sum(len(a) for a,_,_ in parts) for parts in groups)
        if not features:
            raise ValueError("No active directions")
        left = torch.zeros(self.p,width,features,dtype=dtype)
        right = torch.zeros_like(left)
        membership = torch.zeros(self.p,features,self.m,dtype=torch.float64)
        for j, parts in enumerate(groups):
            lo = 0
            for a, b, stages in parts:
                hi = lo+len(a)
                left[j,:,lo:hi] = b
                right[j,:,lo:hi] = a.T
                for t in stages:
                    membership[j,lo:hi,t] += 1
                lo = hi
        self.left, self.right, self.membership = (v.to(device) for v in (left, right, membership))

    def response(self, x, dy, subset):
        """<sum_t adjoint_t x_t^T, B A> for every candidate. Keep the question axis."""
        u = dy.flatten(1,2) @ self.left[subset]
        v = x.flatten(1,2) @ self.right[subset]
        slots = (u*v).view(*x.shape[:3],-1).sum(2).double()
        return (slots @ self.membership[subset]).sum(0)


@dataclass
class State:
    left: torch.Tensor
    right: torch.Tensor
    intercept: torch.Tensor


def evaluate(state, directions):
    # One projection per GEMM batch. Avoid replicating the oracle bank for all 66 rows.
    left = torch.einsum("trpdi,pdf->trpif", state.left,directions.left)
    right = torch.einsum("trpdi,pdf->trpif", state.right,directions.right)
    features = (left*right).sum(-2).double()
    value = torch.einsum("trpf,pfm->trm", features, directions.membership)
    return (value+state.intercept[:,:,None]).cpu().numpy()


class Streaming:
    """One task, independent sketches for T and B. Interim tensors are discarded after finalize."""
    def __init__(self, i, projections, width, device, buckets=32, rank=8, widths=(16,32),
                 dtype=torch.float32):
        self.i, self.p, self.d, self.k, self.rank = i, projections, width, buckets, rank
        self.device, self.dtype = device, dtype
        self.terms = 0
        self.seen = set()
        self.counts = np.zeros((2,self.k))
        self.ledger = torch.zeros(2,buckets+1,projections,width,sum(widths),device=device,dtype=dtype)
        rng = torch.Generator(device=device).manual_seed(101000+i)
        self.omega, self.psi = (torch.randn(projections,width,r,device=device,dtype=dtype,generator=rng)
                                for r in widths)

    @torch.no_grad()
    def add(self, q, denom, directions, fetch):
        if (not len(q) or len(set(q)) != len(q) or self.seen.intersection(q)
                or tuple(denom.shape) != (len(q),) or not torch.isfinite(denom).all() or not (denom>0).all()):
            raise ValueError("Invalid or repeated question")
        self.seen.update(q)
        h = risk.hash_rows(self.i,q,self.k)
        self.counts += h[:,1:].sum(axis=-1)
        self.terms += len(q)
        weighted = -torch.as_tensor(h,device=self.device,dtype=self.dtype)/denom.to(self.dtype)
        val = torch.zeros(4, len(q), directions.m, device=self.device,dtype=torch.float64)
        for start in range(0,self.p,8):
            stop = min(start+8, self.p)
            sl = slice(start,stop)
            for d in range(4):
                x, dy = fetch(d,start,stop)
                x, dy = x.to(self.dtype), dy.to(self.dtype)
                val[d] += directions.response(x,dy,sl)
                # Obtain (gradient @ Omega, gradient.T @ Psi) without a D-by-D gradient.
                right = x.flatten(1,2) @ self.omega[sl]
                left = dy.flatten(1,2) @ self.psi[sl]
                y = dy.mT @ right.view(*x.shape[:3],-1)
                z = x.mT @ left.view(*x.shape[:3],-1)
                parts = torch.cat((y,z),dim=-1).transpose(0,1).reshape(len(q),-1)
                w = weighted[:1] if d == 3 else weighted*.5
                active = self.ledger[:len(w),:,sl]
                active.add_((w@parts).reshape_as(active))
        return val

    def _fit(self, rows, directions, anchor, values):
        shape = (2,self.k+1,self.p,self.d,self.rank)
        left = torch.empty(shape,device=self.device,dtype=self.dtype)
        right = torch.empty_like(left)
        zero = torch.zeros(2,self.k+1,dtype=torch.float64,device=self.device)
        state = State(left,right,zero)
        # Work in slabs of two rows to bound the QR and SVD workspaces.
        raw = rows.flatten(0,1)
        for j in range(0,len(raw),2):
            y, x = raw[j:j+2].flatten(0,1).split((self.omega.size(-1),self.psi.size(-1)),dim=-1)
            a,b = lowrank.compress(y,x,self.psi.repeat(2,1,1),self.rank)
            left.flatten(0,2)[j*self.p:(j+2)*self.p].copy_(a)
            right.flatten(0,2)[j*self.p:(j+2)*self.p].copy_(b)
        pred = evaluate(state,directions)[:,:,anchor]
        # New rows vanish at M_i. Preserve previous affine offsets when merging old rows.
        state.intercept = torch.as_tensor(values - pred,device=self.device,dtype=torch.float64)
        return state

    @torch.no_grad()
    def finalize(self, previous, directions, anchor, total):
        if not self.terms or (previous is None) != (total == 1):
            raise ValueError("Missing eligible history")
        z = self.ledger
        z[:,0].div_(self.terms)
        counts = torch.as_tensor(self.counts,device=self.device,dtype=self.dtype)
        z[:,1:].addcmul_(counts[:,:,None,None,None],z[:,:1],value=-1.).div_(math.sqrt(self.terms))
        single = self._fit(z,directions,anchor,np.zeros((2,self.k+1)))
        if previous is None:
            return single,single
        prev_at = evaluate(previous,directions)[:,:,[anchor]]
        expected = risk.merge(prev_at, np.zeros_like(prev_at), self.i, total)[:,:,0]
        p = 1./total
        e = torch.as_tensor(risk.between(self.i,self.k),device=self.device,dtype=self.dtype)
        for j in range(0,self.p,4):
            sl = slice(j,j+4)
            y,x = lowrank.project(previous.left[:,:,sl],previous.right[:,:,sl],self.omega[sl],self.psi[sl])
            old = torch.cat((y,x),dim=-1)
            rows = z[:,:,sl]
            mean_diff = rows[:,:1] - old[:,:1]
            rows[:,1:].mul_(math.sqrt(p)).add_(old[:,1:],alpha=math.sqrt(1-p))
            rows[:,1:].addcmul_(e[:,:,None,None,None],mean_diff,value=math.sqrt(p*(1-p)))
            rows[:,0].mul_(p).add_(old[:,0],alpha=1-p)
        return single,self._fit(z,directions,anchor,expected)

"""Exit response moments for consecutive pairs of square Q/V projections."""

import torch


def _right_c(x, c):
    """Batch Q and V rows together so neither the weights nor C are repeated."""
    return torch.bmm(x.reshape(len(c), -1, c.size(-1)), c).reshape_as(x)


def _check_pair(c, m):
    if (c.ndim != 3 or not len(c) or not c.size(1) or c.size(1) != c.size(2)
            or m.shape != (2 * len(c), *c.shape[1:]) or c.dtype not in (torch.float32, torch.float64)
            or m.dtype != c.dtype or m.device != c.device):
        raise ValueError("Expected one square input moment per Q/V pair with matching precision")


class History:
    """Equal task means of C, M C and squared response energy per projection."""

    def __init__(self):
        self.count = 0
        self.c = self.h = self.b = None

    @torch.no_grad()
    def update(self, c, m):
        """Add one task's input moments and full committed adapter increments."""
        _check_pair(c, m)
        if self.count and (c.shape != self.c.shape or c.device != self.c.device or c.dtype != self.c.dtype):
            raise ValueError("History layout changed between tasks")
        with torch.autocast(c.device.type, enabled=False):
            h = _right_c(m, c)
            b = (m * h).sum((1, 2))
        if self.count:
            weight = 1 / (self.count + 1)
            self.c.lerp_(c, weight)
            self.h.lerp_(h, weight)
            self.b.lerp_(b, weight)
        else:
            self.c, self.h, self.b = c.clone(), h, b
        self.count += 1

    def state(self):
        return dict(count=self.count, **{
            key: value.to('cpu', copy=True) if value is not None else None
            for key, value in (('c', self.c), ('h', self.h), ('b', self.b))
        })

    @classmethod
    def load(cls, state, device):
        result = cls()
        count = state['count']
        c, h, b = (state[key] for key in ('c', 'h', 'b'))
        if type(count) is not int or count < 0 or (count == 0 and any(t is not None for t in (c, h, b))):
            raise ValueError("Invalid history count")
        if count:
            if not all(torch.is_tensor(t) for t in (c, h, b)):
                raise ValueError("Incomplete history")
            _check_pair(c, h)
            if b.shape != (len(h),) or b.dtype != c.dtype or b.device != c.device:
                raise ValueError("Invalid history energies")
            result.count = count
            result.c, result.h, result.b = (t.detach().to(device, copy=True) for t in (c, h, b))
        return result


class Response:
    """Historical error for a single stage, with any scaling folded into A.

    LoRA parameters are [projection, 2, rank*width] with flattened A then B.
    With fixed A only B is packed, in [projection, 1, width*rank]. All frozen
    branches contribute through their summed dense increment at stage entry.
    """

    @torch.no_grad()
    def __init__(self, history, fixed_a=None, frozen=None):
        self.history = history
        self.count = history.count
        self.gram = None
        if fixed_a is None and frozen is not None:
            raise ValueError("Frozen increments require a fixed input factor")
        if not self.count:
            return
        self.width = history.c.size(-1)
        if fixed_a is None:
            return
        if (fixed_a.ndim != 3 or len(fixed_a) != len(history.h) or fixed_a.size(-1) != self.width
                or fixed_a.dtype != history.c.dtype or fixed_a.device != history.c.device):
            raise ValueError("Fixed input factors do not match the history")
        if frozen is not None:
            _check_pair(history.c, frozen)
        with torch.autocast(history.c.device.type, enabled=False):
            # At the boundary project once in FP64. In particular avoid
            # rotating in a numerical null space of an orthogonal InfLoRA A.
            a64 = fixed_a.double()
            gram = _right_c(a64, history.c.double()) @ a64.mT
            eig, frame = torch.linalg.eigh((gram + gram.mT) * .5)
            norm_c = history.c.diagonal(dim1=-2,dim2=-1).double().sum(-1).repeat_interleave(2)
            tol = 64 * torch.finfo(torch.float64).eps * norm_c * a64.square().sum((1,2))
            good = eig > tol[:,None]
            self.gram64 = (frame * (eig * good)[:,None,:]) @ frame.mT
            self.gram = self.gram64.to(history.c)
            if frozen is None:
                offset = -(history.h.double() @ a64.mT)
                self.constant = history.b.sum()
            else:
                residual = _right_c(frozen.double(), history.c.double()).sub_(history.h)
                offset = residual @ a64.mT
                energy = residual.sub_(history.h).mul_(frozen).sum((1, 2))
                self.constant = (energy + history.b).sum().to(history.b)
            self.offset64 = ((offset @ frame) * good[:,None,:]) @ frame.mT
            self.offset = self.offset64.to(history.c)

    def _active(self, theta):
        if self.count != self.history.count:
            raise ValueError("Rebuild the response after a task boundary")
        if not self.count:
            return False
        if (theta.ndim != 3 or len(theta) != len(self.history.h)
                or theta.size(1) != (1 if self.gram is not None else 2) or theta.size(2) % self.width
                or (self.gram is not None and theta.size(2) != self.gram.size(-1) * self.width)
                or theta.device != self.history.c.device or theta.dtype != self.history.c.dtype):
            raise ValueError("Packed factors do not match the response")
        return True

    def _b(self, theta):
        return theta[..., -1, :].unflatten(-1, (self.width, -1))

    def _a(self, theta):
        return theta[..., 0, :].unflatten(-1, (-1, self.width))

    @torch.no_grad()
    def score(self, theta):
        """Absolute error for reporting. Use change for candidate comparisons."""
        if not self._active(theta):
            return theta.new_zeros(())
        with torch.autocast(theta.device.type, enabled=False):
            b = self._b(theta)
            if self.gram is not None:
                return self.constant + (b * torch.baddbmm(self.offset, b, self.gram, beta=2)).sum()
            a = self._a(theta)
            gram = _right_c(a, self.history.c) @ a.mT
            weighted = torch.baddbmm(self.history.h @ a.mT, b, gram, beta=-2)
            return (self.history.b + (b * weighted).sum((1, 2))).sum()

    @torch.no_grad()
    def gradient(self, theta):
        """Unnormalized derivative of the full squared error in packed coordinates."""
        if not self._active(theta):
            return torch.zeros_like(theta)
        with torch.autocast(theta.device.type, enabled=False):
            b = self._b(theta)
            if self.gram is not None:
                return torch.baddbmm(self.offset, b, self.gram).mul_(2).reshape_as(theta)
            a = self._a(theta)
            ac = _right_c(a, self.history.c)
            ga = torch.baddbmm(b.mT @ self.history.h, b.mT @ b, ac, beta=-1)
            gb = torch.baddbmm(self.history.h @ a.mT, b, ac @ a.mT, beta=-1)
            return torch.stack((ga.flatten(1), gb.flatten(1)), 1).mul_(2)

    def _products(self, b, u, v):
        """Return U^T (B A C - H) V^T and both Grams, with A first in V."""
        # Scan C and H once each for all directions.
        gram = _right_c(v, self.history.c.to(v)) @ v.mT
        err = torch.baddbmm(self.history.h.to(v) @ v.mT, b, gram[:, :b.size(-1)], beta=-1)
        return u.mT @ err, u.mT @ u, gram

    def _lora_quadratic(self, theta, basis):
        """Each tangent L_j = dB_j A + B dA_j shares the same A and B."""
        a, b = self._a(theta), self._b(theta)
        da, db = self._a(basis), self._b(basis)
        p, r, _ = a.shape
        n = len(basis) + 1
        v = torch.cat([a, *da], dim=1)
        u = torch.cat([b, *db], dim=2)

        def blocks(x):
            # [projection, left factor, right factor, rank, rank]
            return x.view(p, n, r, n, r).transpose(2, 3)

        residual, x, y = self._products(b, u, v)
        signed = blocks(residual).diagonal(dim1=-2, dim2=-1).sum((0, 3))
        linear = signed[1:, 0] + signed[0, 1:]

        # For terms U_i V_j and U_k V_l the inner product is the Frobenius
        # pairing of blocks (i,k) of U^T U and (j,l) of V C V^T.
        x, y = blocks(x), blocks(y)
        dims = (0, 3, 4)
        direct = (x[:, 1:, 1:] * y[:, :1, :1] + y[:, 1:, 1:] * x[:, :1, :1]).sum(dims)
        cross = (x[:, 1:, :1] * y[:, :1, 1:]).sum(dims)
        return linear, direct + cross + cross.mT

    @torch.no_grad()
    def quadratic(self, theta, basis):
        """Return a, K for the linearized map's error change 2 a^T z + z^T K z."""
        m = len(basis)
        if not self._active(theta) or not m:
            return theta.new_zeros(m), theta.new_zeros(m, m)
        with torch.autocast(theta.device.type, enabled=False):
            if self.gram is not None:
                directions = basis.flatten(1)
                residual = torch.baddbmm(self.offset, self._b(theta), self.gram)
                linear = directions @ residual.flatten()
                k = directions @ (self._b(basis) @ self.gram).flatten(1).mT
            else:
                linear, k = self._lora_quadratic(theta, basis)
            return linear, (k + k.mT) * .5

    @torch.no_grad()
    def change(self, theta, delta):
        """Exact signed change relative to theta, including the mixed product."""
        if not self._active(theta):
            return theta.new_zeros(())
        with torch.autocast(theta.device.type, enabled=False):
            # Recheck the finite increment in FP64 even when the candidate
            # quadratic was assembled in FP32. No dense candidate M is built.
            precision = theta.dtype
            theta, delta = theta.double(), delta.double()
            if self.gram is not None:
                db = self._b(delta)
                residual = torch.baddbmm(self.offset64, self._b(theta), self.gram64)
                return (db * torch.baddbmm(residual, db, self.gram64, beta=2)).sum().to(precision)
            # Delta M = [dB, B+dB] [A; dA], a single rank-2r product.
            b, db = self._b(theta), self._b(delta)
            u = torch.cat((db, b + db), dim=2)
            v = torch.cat((self._a(theta), self._a(delta)), dim=1)
            residual, x, y = self._products(b, u, v)
            return (2 * residual.diagonal(dim1=-2, dim2=-1).sum() + (x * y).sum()).to(precision)

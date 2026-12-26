"""Signed recomposition of a shared low-rank step. No learned depth parameters."""
import torch
from torch.nn import functional as F


class Calls:
    """Separate autograd leaves with identical values, each used at one invocation.

    weight holds [projection, A/B, rank*width]. Ouro has square Q and V.
    When rows is positive we also retain an example axis for per-task VJPs.
    The graph and the checkpointed backward must use the same leaf.
    """

    def __init__(self, weight, depth, rows=0):
        if weight.ndim != 3 or weight.shape[1] != 2 or depth < 1 or rows < 0:
            raise ValueError("Unexpected shared factor layout")
        self.depth = depth
        self.rows = rows
        self.leaf = weight.detach().expand(rows or 1, depth, *weight.shape).requires_grad_()

    def __enter__(self):
        # Unbind rather than repeatedly slice a large leaf in backward.
        self.parts = [[pair.unbind(1) for pair in layer.unbind(1)] for layer in self.leaf.unbind(1)]
        return self

    def write(self, index, step, x):
        if not 1 <= step <= self.depth:
            raise ValueError("Incorrect call index at adapter")
        a, b = self.parts[step-1][index]
        width = x.shape[-1]
        if self.rows:
            if x.ndim != 3 or x.shape[0] != self.rows:
                raise ValueError("Per-example VJP needs one copy per sequence")
            a = a.to(x.dtype).reshape(self.rows, -1, width)
            b = b.to(x.dtype).reshape(self.rows, width, -1)
            return torch.bmm(torch.bmm(x, a.mT), b.mT)
        return F.linear(F.linear(x, a.to(x.dtype).view(-1, width)), b.to(x.dtype).view(width, -1))

    def gradient(self, loss, *, retain_graph=False):
        grad, = torch.autograd.grad(loss, self.leaf, retain_graph=retain_graph)
        return grad.flatten(2)

    def __exit__(self, *exc):
        del self.parts


def combine(grad, mode):
    """Partition [row, invocation, parameter] contributions before momentum."""
    if mode == "loop":
        return grad.sum(0)
    if mode == "tied":
        return grad.sum(0).sum(0, keepdim=True)
    if mode == "sample" and len(grad) >= grad.shape[1]:
        return torch.stack([x.sum(0) for x in grad.sum(1).tensor_split(grad.shape[1])])
    raise ValueError("Unsupported gradient partition or empty sample group")


class SplitAdam:
    """AdamW without decay, clipping the summed gradient once at unit norm."""

    def __init__(self, count, ref, state=None):
        options = dict(dtype=torch.float32, device=ref.device)
        self.m = torch.zeros(count, ref.numel(), **options)
        self.v = torch.zeros(ref.numel(), **options)
        self.total_m = torch.zeros_like(self.v)
        self.t = 0
        if state is not None:
            if state['m'].shape != self.m.shape or state['v'].shape != self.v.shape or state['step'] < 0:
                raise ValueError("Wrong optimizer layout")
            self.m.copy_(state['m'])
            self.v.copy_(state['v'])
            self.total_m.copy_(state['total_m'])
            self.t = state['step']

    def state(self):
        return dict(m=self.m.cpu(), v=self.v.cpu(), total_m=self.total_m.cpu(), step=self.t)

    @torch.no_grad()
    def update(self, grad):
        if grad.shape != self.m.shape or grad.dtype != torch.float32:
            raise ValueError("Wrong gradient layout")
        self.t += 1
        total = grad.sum(0)
        norm = total.norm()
        scale = (norm + 1.e-6).reciprocal().clamp_max_(1.)
        self.m.lerp_(grad * scale, .1)
        clipped = total * scale
        self.total_m.lerp_(clipped, .1)
        self.v.mul_(.999).addcmul_(clipped, clipped, value=.001)
        denom = (self.v / (1. - .999**self.t)).sqrt_().add_(1.e-8)
        factor = -.0003 / (1. - .9**self.t)
        tied = factor * self.total_m / denom
        if len(grad) == 1:
            return tied[None], norm
        # A tiny common denominator can amplify FP32 cancellation of distinct
        # first moments. Make the physical sum equal the direct Adam proposal.
        steps = (factor * self.m / denom).double()
        steps += (tied.double() - steps.sum(0))/len(steps)
        return steps, norm


def project_response(directions, history, probe):
    """Per-history linear cost and two quadratic costs, same cross-task weights.

    Rows of directions are candidate updates. history is the exact per-example
    derivative of the squared residual, probe is a Rademacher VJP of the residual.
    """
    if history.shape != probe.shape or probe.ndim != 3 or directions.shape[1] != probe.shape[-1]:
        raise ValueError("Invalid historical VJP shape")
    u = directions.double().mT.contiguous()
    linear = history.sum(1).double() @ u
    projected = (probe.flatten(0, 1).double() @ u).view(*probe.shape[:2], -1)
    return linear, projected


def response(directions, history, probe):
    linear, projected = project_response(directions, history, probe)
    total = projected.sum(1, keepdim=True)
    return linear, total.mT @ total, projected.mT @ projected

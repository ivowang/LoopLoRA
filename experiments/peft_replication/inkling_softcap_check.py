"""Isolate the long-answer softcap placement from the frozen body of the model."""
import hashlib
import torch
from experiments.ouro_crg_full_sft.common import write
from .inkling import bounded_softcap
from .protocol import root, check


def compute(head, x, y):
    z = head(x)
    ce = torch.nn.functional.cross_entropy(z, y, reduction='sum')
    grad, = torch.autograd.grad(ce / 4647, x)
    return [z, ce, grad]


def inspect():
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcap
    native = Inkling2LoopSoftcap(30.)
    def head(x):
        return native(x.float())
    torch.manual_seed(101)
    torch.use_deterministic_algorithms(True)
    rows, width = 1682, 200058
    x = torch.randn(rows, width, device='cuda', dtype=torch.bfloat16).requires_grad_()
    y = torch.randint(width, (rows,), device='cuda')
    reports = []
    for call in (head, bounded_softcap(head)):
        torch.cuda.reset_peak_memory_stats()
        hashes = {}
        for name, arr in zip(('softcap', 'ce', 'gradient'), compute(call, x, y), strict=True):
            hashes[name] = hashlib.sha256(arr.detach().cpu().reshape(-1).view(torch.uint8).numpy()).hexdigest()
        reports.append(dict(sha256=hashes, peak_bytes=torch.cuda.max_memory_allocated()))
        del arr
    check(reports[0]['sha256'] == reports[1]['sha256'], "CPU staging changed outputs or gradients")
    record = dict(rows=rows, width=width, tokens=4647, seed=101, native=reports[0], staged=reports[1])
    write(root()/'diagnostics'/'inkling'/'softcap.json', record)
    print(record)


if __name__ == '__main__':
    inspect()

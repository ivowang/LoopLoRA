"""Compare experimental packed projections with native grouped_mm on fixed batches."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from importlib import import_module
from time import monotonic
from unittest.mock import patch

import torch
from experiments.ouro_crg_full_sft.common import log, write
from looplora import fisher
from looplora.training import pack_examples
from .engine import Engine, initialize, train_data
from . import inkling_gemm
from .inkling_gate import Gated
from .inkling_gemm import product
from .inkling_probes import observations
from .precision import compare
from .protocol import check, plan, root


@contextmanager
def experimental(backend):
    """Diagnostic only. No production entry point imports these kernels."""
    relative = import_module("experiments.trace-native-ce-seed11.inkling_relative_bias")
    with ExitStack() as stack:
        counts = stack.enter_context(relative.optimized(backend))
        stack.enter_context(inkling_gemm.direct(backend))
        for layer in backend.model.model.layers:
            stack.enter_context(patch.object(layer.mlp.experts, "_apply_gate", Gated.apply))
        yield counts


def kernels(backend):
    """Check both projection directions with sparse one-hot inputs."""
    gen = torch.Generator(device="cuda").manual_seed(101)
    # Include empty experts, singletons, both tile boundaries, and a large
    # backward pass. The smaller cases also occur in the real pilots.
    sizes = [0, 1, 11, 64, 65, 127, 128, 129] * 16
    n = sum(sizes)
    counts = torch.tensor(sizes, device="cuda")
    offsets = counts.cumsum(0, dtype=torch.int32)
    expert_id = torch.repeat_interleave(torch.arange(128, device="cuda"), counts, output_size=n)
    identity, gates = {}, []
    for layer in (12, 23):
        e = backend.model.model.layers[layer].mlp.experts
        for key in ("gate_up_proj", "down_proj"):
            w = getattr(e, key)
            packed = (w, None, None)
            if layer == 12:
                md = getattr(e.parametrizations, key)
                packed = (md.original, md[0].scales, md[0].table)
            for backwards in (False, True):
                mat = w if backwards else w.transpose(1, 2)
                idx = torch.randint(mat.size(1), (n,), generator=gen, device='cuda')
                inputs = torch.zeros(n, mat.size(1), device='cuda', dtype=torch.bfloat16)
                inputs.scatter_(1, idx[:, None], 1.)
                expected = mat[expert_id, idx]
                output = product(inputs, packed, offsets, trans=backwards)
                check(torch.equal(expected, output), "Projection columns do not match the native weight")
                identity[f"{layer}_{key}_{int(backwards)}"] = output.numel()
                del mat, expected, output, inputs
            del w, packed
    for scale in (.1, 1., 12., 48.):
        x = (torch.randn(4096, 2304, generator=gen, dtype=torch.bfloat16, device='cuda')*scale).requires_grad_()
        dy = torch.randn(4096, 1152, generator=gen, dtype=x.dtype, device=x.device)
        a, b = e._apply_gate(x), Gated.apply(x)
        ua, = torch.autograd.grad(a, x, dy)
        ub, = torch.autograd.grad(b, x, dy)
        check(torch.equal(a, b) and torch.equal(ua, ub), "Gate forward or backward mismatch")
        gates.append(dict(scale=scale, outputs=a.numel(), input_gradients=ua.numel()))
    return dict(expert_columns=identity, gates=gates)


def probe(e, example, depth):
    seed = 101*1009+8+(depth-2)*3
    batch = pack_examples([example], e.backend.tokenizer.pad_token_id, "cuda")
    gens = [torch.Generator(device="cuda").manual_seed(seed+i) for i in range(3)]
    direct = observations(e.bank, batch, depth, gens, 8)
    parts = e.bank.parts()
    records = []
    sample = torch.multinomial
    draws = []
    def capture(*args, **kwargs):
        draws.append(sample(*args, **kwargs))
        return draws[-1]
    for i, (before, after, group, count, expected_draw) in enumerate(direct):
        gen = torch.Generator(device="cuda").manual_seed(seed+i)
        try:
            for p in parts:
                p.prepare_output_probe(8, generator=gen)
            check(torch.equal(before, gen.get_state()), "RNG before sampling")
            with patch.object(torch, "multinomial", capture):
                grads, nt = fisher.score_gradients(e.bank, batch, [p.probe for p in parts],
                                                   device="cuda", depth=depth, generator=gen)
        finally:
            for p in parts:
                p.clear_probe()
        check(nt == count and torch.equal(after, gen.get_state()), "Count or RNG after sampling")
        check(len(draws) == i+1, "Expected one probe draw")
        records.append(dict(compare(torch.cat(group).cpu(), torch.cat(grads).cpu()), tokens=nt,
                            different_draws=int((draws[-1] != expected_draw).sum())))
    return records


def update(e, base, batch, variant):
    relative = import_module("experiments.trace-native-ce-seed11.inkling_relative_bias")
    e.restore(base)
    ctx = experimental(e.backend) if variant == 'direct' else relative.optimized(e.backend)
    torch.cuda.reset_peak_memory_stats()
    with ctx as info:
        torch.cuda.synchronize()
        tic = monotonic()
        stats = e.update(batch)
        torch.cuda.synchronize()
        elapsed = monotonic()-tic
    gradients = torch.cat([p.grad.flatten() for p in e.params]).detach().cpu()
    factors = torch.cat([p.detach().flatten() for p in e.params]).cpu()
    return dict(**stats, peak_bytes=torch.cuda.max_memory_allocated(), seconds=elapsed, bias=info), gradients, factors


def inspect():
    mode = 'default' if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction else 'strict'
    target = root()/'diagnostics'/'inkling'/f'{mode}.json'
    backend = initialize('inkling-crg')
    results = dict(kernels=kernels(backend))
    log("inkling_kernel_checks", **results["kernels"])
    torch.cuda.empty_cache()
    e = Engine('inkling-crg', False, backend)
    e.activate()
    initial = e.snapshot()
    for tag, anchors in (('inkling-crg', [('mixed', 1), ('cl512', 24309)]),
                         ('inkling-trace', [('mixed', 1), ('cl512', 21428)])):
        e.tag, e.bench = tag, tag.split('-')[1]
        data = train_data(tag, backend)
        for arm, step in anchors:
            group = [data[t][i] for t, i in plan(tag, arm).batches[step-1]]
            name = f"{tag}-{arm}-{step}"
            log("inkling_diagnostic", name=name, sizes=[len(x.ids) for x in group])
            a, ga, pa = update(e, initial, group, 'direct')
            result = dict(direct=a)
            try:
                b, gb, pb = update(e, initial, group, 'native')
                result.update(native=b, gradient=compare(ga,gb), change=compare(pa-p0(initial, e), pb-p0(initial, e)))
            except torch.cuda.OutOfMemoryError:
                result['native_oom'] = True
            torch.cuda.empty_cache()
            results[name] = result
            write(target, results)
            log("inkling_compared", name=name, **result)
        if tag.endswith('crg'):
            e.restore(initial)
            e.bank.finish_task()
            e.backend.model.eval()
            with experimental(backend):
                for depth in (2,3):
                    result = probe(e, data[0][0], depth)
                    log('probe_check', depth=depth, results=result)
                    results[f"probes_{depth}"] = result
    write(target, results)


def p0(initial, e):
    # Use the saved initial tensors in the same named-parameter order as the gradients.
    by_id = {}
    for name, layer in e.bank.layers.items():
        branch = layer.parts["all"].branches[0]
        saved = initial["weights"][name]["all"]["branches"][0]
        by_id[id(branch.a)] = saved["a"]
        by_id[id(branch.b)] = saved["b"]
    return torch.cat([by_id[id(z)].flatten() for z in e.params])


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--no-reduced-precision", action="store_true",
                     help="Disable BF16 reduced-precision reductions and keep split-K enabled")
    if cli.parse_args().no_reduced_precision:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, True)
    inspect()

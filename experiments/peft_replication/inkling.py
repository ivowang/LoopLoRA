"""Inkling-specific entry points. Keep training and evaluation in isolated processes."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch
from experiments.ouro_crg_full_sft.common import lock, sha
from . import engine, preflight, train, inkling_gemm, inkling_gate, inkling_probes
from .protocol import ARMS, HERE, TAGS, check


def code_id(tag):
    modules = ("train", "engine", "protocol", "inkling", "inkling_gemm", "inkling_gate", "inkling_probes")
    return {m: sha(HERE/f"{m}.py") for m in modules}


@contextmanager
def optimized(backend):
    """Preserve native routing, readouts, residual copies and loss."""
    relative = import_module("experiments.trace-native-ce-seed11.inkling_relative_bias")
    with ExitStack() as stack:
        counts = stack.enter_context(relative.optimized(backend))
        stack.enter_context(inkling_gemm.direct(backend))
        for layer in backend.model.model.layers:
            experts = layer.mlp.experts
            check(experts.act_fn.gate_softcap.softcap == 4. and experts.act_fn.up_softcap.softcap == 25.,
                  "Different Inkling expert activation")
            stack.enter_context(patch.object(experts, "_apply_gate", inkling_gate.Gated.apply))
        stack.enter_context(patch.object(engine, "calibrate_shared", inkling_probes.parallel))
        yield counts


@contextmanager
def session():
    """Each call constructs a fresh backend and releases all patches after use."""
    with ExitStack() as stack:
        def load(tag):
            check(tag in TAGS[1:], "Expected Inkling")
            backend = engine.initialize(tag)
            stack.enter_context(optimized(backend))
            return backend
        stack.enter_context(patch.object(train, 'initialize', load))
        stack.enter_context(patch.object(train, 'code_id', code_id))
        stack.enter_context(patch.object(preflight, 'initialize', load))
        yield


def main():
    cli = ArgumentParser()
    cli.add_argument("tag", choices=TAGS[1:])
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--stop", type=int)
    args = cli.parse_args()
    with session():
        if args.pilot:
            check(args.arm in ("mixed", "cl512") and not args.stop, "Choose mixed or cl512 for pilots")
            preflight.pilot(args.tag, args.arm == 'mixed')
        else:
            with lock(train.train_dir(args.tag, args.arm)/'train.lock'):
                train.train(args.tag, args.arm, stop=args.stop)


if __name__ == "__main__":
    main()

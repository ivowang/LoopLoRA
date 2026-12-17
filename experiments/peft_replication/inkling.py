"""Inkling-specific entry points. Keep training and evaluation in isolated processes."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager, nullcontext
from unittest.mock import patch
import os
import torch
from experiments.ouro_crg_full_sft.common import lock
from . import engine, preflight, train
from .protocol import ARMS, TAGS, check
from .inkling_recipe import code_id, record_pilot, verify_run


def bounded_softcap(original):
    """Only change where autograd keeps the FP32 tanh output for long targets."""
    def forward(logits):
        if logits.size(0) <= 1024 or not torch.is_grad_enabled():
            return original(logits)
        # The largest TRACE microbatch has 1,682 labels x 200,058 classes.
        # Overlap with the two cross-entropy backward buffers exceeds 31 GiB.
        # Keep arithmetic, reduction order and the full logit shape unchanged.
        with torch.autograd.graph.save_on_cpu():
            return original(logits)
    return forward


@contextmanager
def native(backend):
    """Preserve native routing, readouts, residual copies and loss."""
    from transformers import GenerationConfig
    # The text-only constructor falls back to EOS 200006. The release and
    # tokenizer specify 199999, the same ID appended to the supervised target.
    generation = GenerationConfig.from_pretrained(os.environ["INKLING_SNAPSHOT"], local_files_only=True)
    check(generation.eos_token_id == backend.tokenizer.eos_token_id == 199999 and
          generation.pad_token_id == backend.tokenizer.pad_token_id == 199998,
          "Pinned generation/tokenizer mismatch")
    generation.do_sample = False
    with ExitStack() as stack:
        stack.enter_context(patch.object(backend.model, 'generation_config', generation))
        # The stock decode heuristic switches to batched_mm and duplicates expert weights.
        # Retain the verified grouped dispatch for both prefill and subsequent tokens.
        stack.enter_context(patch.object(backend.model, '_optimize_model_for_decode', nullcontext))
        # Non-reentrant checkpointing can propagate LoRA gradients without
        # requesting gradients of the frozen input embeddings.
        check(not backend.model.get_input_embeddings().weight.requires_grad and
              backend.model.config._experts_implementation == "grouped_mm" and
              backend.model.config._attn_implementation == "eager", "Unexpected native configuration")
        backend.model.disable_input_require_grads()
        stack.callback(backend.model.enable_input_require_grads)
        yield


@contextmanager
def session():
    """Each call constructs a fresh backend and releases all patches after use."""
    with ExitStack() as stack:
        def load(tag):
            check(tag in TAGS[1:], "Expected Inkling")
            backend = engine.initialize(tag)
            # Keep the native gather backward on 2,048-token sequences. Move
            # frozen vocabulary matrices off device between uses only in TRACE
            # training. Accelerate brings them back to CUDA for each operation.
            if tag == 'inkling-trace':
                from accelerate import cpu_offload
                for module in (backend.model.get_input_embeddings(), backend.model.lm_head):
                    cpu_offload(module, execution_device=backend.readout_device)
            stack.enter_context(native(backend))
            stack.enter_context(patch.object(backend, 'postprocess_logits',
                                             bounded_softcap(backend.postprocess_logits)))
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
            method = 'mixed' if args.arm == 'mixed' else 'cl'
            def store(path, data):
                record_pilot(args.tag, method, path, data)
            with patch.object(preflight, 'write', store):
                preflight.pilot(args.tag, args.arm == 'mixed')
        else:
            verify_run(args.tag)
            with lock(train.train_dir(args.tag, args.arm)/'train.lock'):
                train.train(args.tag, args.arm, stop=args.stop)


if __name__ == "__main__":
    main()

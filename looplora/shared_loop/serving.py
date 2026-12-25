"""Opt-in offline scheduling for an already installed, single-checkpoint vLLM backend."""


def generate_queued(backend, inputs, limits):
    """Submit pre-tokenized prompts once and return completions in caller order.

    Budgets travel with requests. No task label or reference is passed to the model.
    This changes batch shapes and may change BF16 greedy outputs. Keep the original
    backend's _completions path when reproducing the historical experiments.
    """
    engine = backend.engine
    if engine.llm_engine.has_unfinished_requests():
        raise RuntimeError("Expected an idle engine with one set of weights.")
    if len(inputs) != len(limits) or any(
        type(cap) is not int or cap < 1 or not ids or len(ids) + cap > backend.config.max_length
        for ids, cap in zip(inputs, limits)
    ):
        raise ValueError("Provide one positive decoding budget per nonempty, pre-truncated prompt.")
    if not inputs:
        return []
    # Start large budgets early to give long answers a chance to finish before the tail.
    order = sorted(range(len(inputs)), key=lambda i: (-limits[i], -len(inputs[i])))
    params = [backend.sampling_params(temperature=0., max_tokens=limits[i], detokenize=False) for i in order]
    requests = [{"prompt_token_ids": inputs[i]} for i in order]
    outputs = engine.generate(requests, params, use_tqdm=False)
    if engine.llm_engine.has_unfinished_requests() or len(outputs) != len(order):
        raise RuntimeError("Incomplete vLLM queue.")
    restored = [None] * len(inputs)
    for i, item in zip(order, outputs, strict=True):
        if item.prompt_token_ids != inputs[i] or len(item.outputs) != 1:
            raise RuntimeError("Changed greedy sample count or prompt tokens.")
        out = item.outputs[0]
        if (not 0 < len(out.token_ids) <= limits[i] or out.finish_reason not in ("length", "stop")
                or (out.finish_reason == "length" and len(out.token_ids) != limits[i])):
            raise RuntimeError("Invalid vLLM completion or budget.")
        restored[i] = out
    return restored

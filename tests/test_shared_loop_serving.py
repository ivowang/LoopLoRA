"""Checks for the optional single-checkpoint, per-request vLLM queue."""
from types import SimpleNamespace as Obj

import pytest

from looplora.shared_loop.serving import generate_queued


class Engine:
    def __init__(self):
        self.config = Obj(max_length=16)
        self.engine = self
        self.llm_engine = self
        self.sampling_params = Obj
        self.calls = []
        self.pending = False
        self.corrupt = None

    def has_unfinished_requests(self):
        return self.pending

    def generate(self, prompts, params, *, use_tqdm):
        assert not use_tqdm
        self.calls.append((prompts, params))
        out = []
        for q, spec in zip(prompts, params, strict=True):
            assert spec.temperature == 0 and spec.detokenize is False
            p = q["prompt_token_ids"]
            sample = Obj(token_ids=[p[-1]] * spec.max_tokens, finish_reason="length")
            out.append(Obj(outputs=[sample], prompt_token_ids=p))
        if self.corrupt == "reorder":
            return out[::-1]
        if self.corrupt == "many":
            out[0].outputs *= 2
        if self.corrupt == "overflow":
            out[0].outputs[0].token_ids.append(4)
        if self.corrupt == "pending":
            self.pending = True
        if self.corrupt == "short":
            return out[:-1]
        return out


def test_one_queue_retains_budgets_and_input_order_including_replicas():
    b = Engine()
    inputs = [[1, 2], [13], [3], [5, 6], [3], [4]]
    outputs = generate_queued(b, inputs, [2, 6, 4, 4, 4, 4])
    assert len(b.calls) == 1
    prompts, params = b.calls[0]
    assert [p["prompt_token_ids"][-1] for p in prompts] == [13, 6, 3, 3, 4, 2]
    assert [p.max_tokens for p in params] == [6, 4, 4, 4, 4, 2]
    assert [o.token_ids for o in outputs] == [[2]*2, [13]*6, [3]*4, [6]*4, [3]*4, [4]*4]
    assert not generate_queued(b, [], [])
    assert len(b.calls) == 1


@pytest.mark.parametrize("bad", ["reorder", "many", "overflow", "pending", "short"])
def test_queue_detects_unfinished_or_malformed_results(bad):
    b = Engine()
    b.corrupt = bad
    with pytest.raises(RuntimeError):
        generate_queued(b, [[1], [2]], [2, 4])


@pytest.mark.parametrize("ids,limits", [([[1]], []), ([[]], [1]), ([[1]], [0]),
                                         ([[1]], [16]), ([[1]], [1.2]), ([[1]], [True])])
def test_reject_invalid_budgets_before_submission(ids, limits):
    b = Engine()
    with pytest.raises(ValueError):
        generate_queued(b, ids, limits)
    assert not b.calls


def test_queue_does_not_attach_to_unrelated_pending_work():
    b = Engine()
    b.pending = True
    with pytest.raises(RuntimeError):
        generate_queued(b, [[1]], [2])
    assert not b.calls

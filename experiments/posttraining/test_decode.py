import os
from types import SimpleNamespace

import pytest
import torch

from .decode import install, materialize, seed_for, prompt_ids


def test_seeds_are_repeatable_and_unrelated_to_global_order():
    # Includes repeated calls as would be used for the other arm.
    ids = [f"sample-{i}" for i in range(2304)]
    s = {(i, j): seed_for("rl", i, j) for i in ids for j in range(8)}
    assert len(set(s.values())) == len(s)
    assert all(s[i, j] == seed_for("rl", i, j) for j in range(8) for i in reversed(ids))
    assert s["sample-0", 0] != seed_for("dev", "sample-0", 0)


def test_read_actual_sampled_logprobs():
    output = SimpleNamespace(token_ids=(123, 2),
                             logprobs=[{123: SimpleNamespace(logprob=-1.2)},
                                       {2: SimpleNamespace(logprob=-.2)}], finish_reason="stop")
    assert materialize(output, True) == dict(ids=[123, 2], old=[-1.2, -.2], end="stop")
    output.token_ids = (123, 0)
    with pytest.raises(KeyError):
        materialize(output, True)
    output.token_ids = ()
    with pytest.raises(ValueError):
        materialize(output, False)


class Tiny:
    def __init__(self):
        self.model = self
        self.layers = [SimpleNamespace(self_attn=SimpleNamespace(
            qkv_proj=SimpleNamespace(weight=torch.ones(6, 2))))]


def test_install_exact():
    target = Tiny()
    src = torch.full((6, 2), 2.)
    assert install(target, weights=[src])
    src.zero_()
    torch.testing.assert_close(target.layers[0].self_attn.qkv_proj.weight, torch.full((6, 2), 2.))
    with pytest.raises(ValueError):
        install(target, weights=[src.t()])


@pytest.mark.skipif("BASE_MODEL" not in os.environ, reason="requires Ouro")
def test_prompt_template():
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"], trust_remote_code=True)
    ids = prompt_ids(t, "Write a short answer.")
    assert t.decode(ids).endswith("<|im_start|>assistant\n")
    with pytest.raises(ValueError):
        prompt_ids(t, "no <|im_end|>")

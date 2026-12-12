from types import SimpleNamespace

import pytest
import torch
from torch import nn

from looplora.hide_prompt import HiDePrompt
from looplora.prompt_runtime import (PromptVLLM, _set_head, assemble_prefix, causal_targets, last_source_indices,
                                     load_prompt_config, read_stage_journal)
from looplora.run import Config, write_json
from looplora.training import Encoded, pack_examples


def test_prompt_positions_keep_label_alignment_and_source_summary():
    embedding = nn.Embedding(20, 4)
    examples = [Encoded([0, 1, 2, 3, 4], [3, 4]), Encoded([0, 7, 8], [8])]
    batch = pack_examples(examples, 0, "cpu")
    prefix = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4).requires_grad_()
    hidden = assemble_prefix(embedding, batch.ids, prefix)
    torch.testing.assert_close(hidden[:, :2], prefix)
    torch.testing.assert_close(hidden[:, 2:], embedding(batch.ids))
    synthetic = torch.arange(14).reshape(2, 7, 1)
    targets, labels = causal_targets(synthetic, batch.labels, 2)
    assert targets.flatten().tolist() == [4, 5, 10]
    assert labels.tolist() == [3, 4, 8]
    assert last_source_indices(batch.labels, 2).tolist() == [4, 3]
    hidden.sum().backward()
    assert prefix.grad is not None


def test_prompt_config_catches_context_changes(tmp_path):
    config = Config(manifest=str(tmp_path / "manifest.json"), run_dir=str(tmp_path), order="order1",
                    method="lora", epochs=5, eval_backend="vllm", deferred_evaluation=True,
                    full_task_grid=True, activation_checkpointing=True, depths=(4,), panel_cap=0,
                    calibration_cap=128, frozen_reference=str(tmp_path / "frozen-reference.json"))
    path = tmp_path / "config.json"
    payload = {"method": "coda-prompt", "training": vars(config), "learning_rate": .002}
    write_json(path, payload)
    prompt = load_prompt_config(path)
    assert prompt.length == 32
    assert prompt.training.max_length == 2048
    payload["training"]["microbatch_tokens"] = 2048
    write_json(path, payload)
    with pytest.raises(ValueError, match="token budget"):
        load_prompt_config(path)


def test_partial_stage_journal_is_bound_to_checkpoint_and_inputs(tmp_path):
    path = tmp_path / "stage-1.json"
    metadata = {"stage": 1, "depth": 4, "checkpoint_sha256": "right"}
    assert read_stage_journal(path, metadata, ["a", "b"]) == {}
    write_json(path, metadata | {"scores": {"a": {"score": .1}}})
    assert read_stage_journal(path, metadata, ["a", "b"]) == {"a": {"score": .1}}
    with pytest.raises(ValueError, match="provenance"):
        read_stage_journal(path, metadata | {"checkpoint_sha256": "wrong"}, ["a", "b"])
    with pytest.raises(ValueError, match="tasks"):
        read_stage_journal(path, metadata, ["b"])


def test_vllm_checks_embedding_input_placeholder_and_sample_count():
    class Engine:
        def generate(self, prompts, params, *, use_tqdm):
            assert params == {"temperature": 0., "max_tokens": 7, "detokenize": False, "logprobs": None}
            return [SimpleNamespace(prompt_token_ids=[0] * len(prompt["prompt_embeds"]),
                                    outputs=[SimpleNamespace(token_ids=[index])])
                    for index, prompt in enumerate(prompts)]

    runtime = PromptVLLM.__new__(PromptVLLM)
    runtime.sampling_params = dict
    runtime.engine = Engine()
    outputs = runtime.complete([torch.ones(6, 4), torch.ones(4, 4)], 7)
    assert [item.token_ids for item in outputs] == [[0], [1]]


def test_native_logit_wrapper_matches_training_readout_and_restores_base():
    class Native(nn.Module):
        def forward(self, head, hidden):
            return head(hidden)

    reference = Native()
    head = nn.Linear(8, 16, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    model = SimpleNamespace(lm_head=head, logits_processor=reference)
    bank = HiDePrompt(8, 4, 16, head_rank=2)
    with torch.no_grad():
        for factor in bank.head_parameters():
            factor.normal_(std=.1)
    hidden = torch.randn(3, 8, dtype=torch.bfloat16)
    _set_head(model, factors=bank.head_parameters())
    torch.testing.assert_close(model.logits_processor(head, hidden), bank.project(hidden, head), rtol=0, atol=0)
    _set_head(model, factors=None)
    assert model.logits_processor is reference

from dataclasses import asdict
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from looplora import prompt_evaluation, prompt_train
from looplora.backends import MODEL_REVISIONS
from looplora.hide_prompt import HiDePrompt
from looplora.prompt_runtime import (PromptConfig, PromptVLLM, _set_head, assemble_prefix, causal_targets,
                                     last_source_indices, load_prompt_config, read_stage_journal)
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


def test_inkling_prompt_config_accepts_only_native_depth(tmp_path):
    settings = Config("manifest.json", str(tmp_path), "order1", model="inkling", method="lora",
                      train_depth=3, depths=(3,), primary_depths=(3,), calibration_cap=128, panel_cap=0,
                      full_task_grid=True, deferred_evaluation=True, eval_backend="vllm",
                      frozen_reference="frozen.json")
    PromptConfig(settings, "coda-prompt", .002).validate()
    settings.train_depth = 4
    settings.depths = settings.primary_depths = (4,)
    with pytest.raises(ValueError):
        PromptConfig(settings, "coda-prompt", .002).validate()


@pytest.mark.parametrize("method", ["hide-prompt", "coda-prompt"])
def test_inkling_prompt_run_uses_native_depth_head_and_runtime(tmp_path, monkeypatch, method):
    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(9, 4)
            self.lm_head = nn.Linear(4, 7, bias=False)

        def get_input_embeddings(self):
            return self.embedding

    class Backend:
        model = Decoder().requires_grad_(False)
        tokenizer = SimpleNamespace(pad_token_id=0, bos_token_id=None, eos_token_id=6,
                                    encode=lambda text, **kwargs: [ord(c) % 5 + 1 for c in text])

        @staticmethod
        def postprocess_logits(logits):
            return logits.float().tanh()

        def project(self, hidden):
            return self.postprocess_logits(self.model.lm_head(hidden))

        def hidden_from_embeds(self, embeddings, attention_mask, depths):
            assert depths in ((3,), (3, 2))
            states = (embeddings * attention_mask[..., None]).cumsum(1)
            return tuple(states * depth for depth in depths)

        def hidden(self, ids, attention_mask, depth):
            return self.hidden_from_embeds(self.model.embedding(ids), attention_mask, (depth,))[0]

    class Engine:
        def __init__(self, config, length):
            self.embedding = Backend.model.embedding.weight
            self.vocab_size = Backend.model.lm_head.out_features
            self.length = length

        def set_head(self, factors):
            assert factors[1].shape[0] == self.vocab_size

        def predict(self, ids, prefixes, maximum):
            assert prefixes.shape == (len(ids), self.length, self.embedding.shape[1])
            return [("favor", "stop")] * len(ids)

    task = "C-STANCE"
    task_dir = tmp_path / task
    task_dir.mkdir()
    records = [{"id": f"{task}:{i}", "prompt": "What stance?", "target": "favor"} for i in range(2)]
    for split in ("train", "calibration", "test"):
        (task_dir / f"{split}.jsonl").write_text("\n".join(map(json.dumps, records)) + "\n")
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"orders": {"order1": [task]}})
    frozen = tmp_path / "frozen.json"
    frozen_point = {"score": 0., "count": len(records), "ids_sha256": prompt_evaluation.sample_digest(records)}
    write_json(frozen, {"scores": {"0": {"3": {task: frozen_point}}}})
    training = Config(str(manifest), str(tmp_path), "order1", model="inkling", method="lora", device="cpu",
                      train_depth=3, depths=(3,), primary_depths=(3,), auxiliary_depth_weight=.2,
                      max_length=256, micro_batch=2, effective_batch=2, calibration_cap=2, panel_cap=0,
                      full_task_grid=True, deferred_evaluation=True, frozen_reference=str(frozen))
    config = PromptConfig(training, method, .002, length=2, components=1, head_rank=2)
    config_path = tmp_path / "config.json"
    write_json(config_path, asdict(config))
    monkeypatch.setattr(prompt_train, "load_backend", lambda *args, **kwargs: Backend())
    monkeypatch.setattr(prompt_evaluation, "load_backend", lambda *args, **kwargs: Backend())
    monkeypatch.setattr(prompt_evaluation, "_evaluator_identity", lambda train: {})
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    runtime = ModuleType("looplora.inkling_vllm")
    runtime.InklingPromptVLLM = Engine
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)

    assert prompt_train.checkpoint_identity(config)["model_revision"] == list(MODEL_REVISIONS["inkling"])
    prompt_train.train_prompt_run(config)
    checkpoint = torch.load(tmp_path / "stage-1.pt", weights_only=True)
    if method == "hide-prompt":
        assert checkpoint["bank"]["output_factor"].shape == (7, 2)
    queries = tmp_path / "queries.pt"
    prompt_evaluation.cache_queries(config, queries)
    assert prompt_evaluation.cached_inputs(queries)["meta"]["depth"] == 3
    prompt_evaluation.evaluate_prompt(config, config_path, queries, 1, 1)
    prompt_evaluation.finalize_prompt(config, config_path)
    result = json.loads((tmp_path / "results.json").read_bytes())
    assert result["scores"]["0"] == {"3": {task: frozen_point}}
    assert result["summary"]["3"]["average"] == 1.

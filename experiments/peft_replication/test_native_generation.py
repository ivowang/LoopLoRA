"""No model or GPU required. Audit cache boundaries, padding, EOS and replay."""
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from experiments.ouro_crg_full_sft.common import digest, read, sha
from . import native_generation as gen, native_decode as decoder
from .protocol import HERE


def test_direct_native_generate(monkeypatch):
    from transformers import cache_utils
    class Layer:
        def get_seq_length(self):
            return 4
    class Cache:
        layers = [Layer() for _ in range(96)]
    monkeypatch.setattr(cache_utils, "DynamicCache", Cache)
    monkeypatch.setattr(cache_utils, "DynamicLayer", Layer)
    ids = torch.tensor([[0,2,3],[4,5,6]])
    mask = (ids != 0).long()
    def call(x, **kw):
        assert torch.equal(x,ids) and torch.equal(kw.pop("attention_mask"),mask)
        assert kw == dict(exit_at_step=3, pad_token_id=0, do_sample=False, max_new_tokens=2,
                          use_cache=True, cache_implementation="dynamic_full",
                          output_scores=False, return_dict_in_generate=True)
        return SimpleNamespace(sequences=torch.cat([x,ids[:,:2]],1), past_key_values=Cache())
    b = SimpleNamespace(model=SimpleNamespace(generate=call), calls=[1,2,3,4]*2,
                        depth_config=lambda d:nullcontext(), verify_generation_calls=lambda d:None)
    assert gen.generate(b,ids,mask,2).sequences.shape == (2,5)
    Cache.layers.pop()
    with pytest.raises(ValueError, match="recurrent KV"):
        gen.generate(b,ids,mask,2)


def test_padding_termination_and_independent_replay(monkeypatch):
    rows = [dict(id=i,prompt=str(i)) for i in range(3)]
    prompts = [[9,3,1],[3],[4,1]]
    task = "FOMC"
    cap = gen.EVAL_TOKENS[task]
    tok = SimpleNamespace(decode=lambda seq, **kw:"".join(str(x) for x in seq if x))
    monkeypatch.setattr(gen, "prompt_ids", lambda tok, p, n:prompts[int(p)])
    monkeypatch.setattr(gen, "tokenizer", lambda:tok)
    monkeypatch.setattr(gen, "audit_inputs", lambda task:(rows,prompts))
    inputs = [[[0,0,3],[0,4,1],[9,3,1]], [[0,0,1],[0,1,1],[1,1,1]]]
    raw = [[0]*cap,[4]+[0]*(cap-1),[1]*cap]
    b = SimpleNamespace(tokenizer=tok, blocks=[(digest(inputs),cap,raw)])
    primary = [dict(id=0,prediction="1"*cap,generated_tokens=cap,finish_reason="length"),
               dict(id=1,prediction="",generated_tokens=1,finish_reason="stop"),
               dict(id=2,prediction="4",generated_tokens=2,finish_reason="stop")]
    outputs = gen.collect(b,task,rows,primary,[(3,3)],False)
    replay = [dict(id=r["id"],prediction=r["prediction"]) for r in primary]
    assert gen.collect(b,task,rows,replay,[],True) == outputs
    items,batches,blocks = outputs
    assert [i["token_ids"] for i in items] == [[1]*cap,[0],[4,0]]
    info = dict(source=dict(task=task), rows_sha256=digest(items), recipe="test",
                batches=batches, cache_batches=blocks)
    gen.verify_blocks(info,items,"test")
    bad = deepcopy(info)
    bad["cache_batches"][0]["kv_length"] -= 1
    with pytest.raises(ValueError, match="cache length"):
        gen.verify_blocks(bad,items,"test")
    changed = deepcopy(items)
    changed[2]["token_ids"].append(0)
    with pytest.raises(ValueError, match="termination"):
        gen.verify_blocks(dict(info,rows_sha256=digest(changed)),changed,"test")
    raw[0][1] = 1
    with pytest.raises(ValueError, match="Post-EOS"):
        gen.collect(b,task,rows,primary,[(3,3)],False)


def test_replay_receipt_validation():
    proof = dict(source={"task":"C-STANCE","kind":"primary"}, recipe="native",
                 score=.5, rows=5, texts="t", rows_sha256="a", batches=[], cache_batches=[])
    replay = dict(proof,source=dict(proof["source"],kind="replay"))
    decoder.check_pair(proof,replay)
    for k in ("rows_sha256", "texts", "cache_batches", "recipe", "score", "source"):
        bad = dict(replay)
        bad[k] = {"task":"FOMC","kind":"replay"} if k=="source" else "changed"
        with pytest.raises(ValueError, match="Independent generation"):
            decoder.check_pair(proof,bad)


def test_archived_native_generation():
    folder = HERE/"preflight"/gen.ARCHIVE
    recipe = read(folder/"generation.json")
    assert recipe["training"] == sha(folder/"dependencies.json")
    assert recipe["cache_implementation"] == "dynamic_full" and recipe["cache_layers"] == 96
    assert all(sha(HERE/name)==sig for name,sig in recipe["sources"].items())
    control = read(folder/"cache-cpu.json")
    assert control["code"] == sha(HERE/"native_check.py") and control["generation"] == digest(recipe)
    assert [sum(v[k] for v in control["inventory"].values()) for k in
            ("rows","batches","padded_rows","padded_batches")] == [1683,59,1461,47]
    for key in ("float32", "bfloat16", "trace"):
        checks = control[key]["modes"]
        ref = checks["dynamic_full"]
        assert ref["cache"] == "DynamicCache"
        assert checks["default"]["tokens"] != ref["tokens"] == checks["no_cache"]["tokens"]
        assert all(v == 0 for row in checks["repository"]["max_abs_per_row"] for v in row)
        assert all(len(row)==1 for row in checks["default"]["mask"])
        assert ref["mask"] == checks["no_cache"]["mask"]


def test_archived_cuda_cache_controls():
    folder = HERE/"preflight"/gen.ARCHIVE
    cpu, cuda = [read(folder/f"cache-{device}.json") for device in ("cpu","cuda")]
    assert all(cpu[k]==cuda[k] for k in ("code","training","generation","inventory","torch"))
    assert cuda["device"] == "cuda"
    for name in ("float32","bfloat16","trace"):
        cuda_check = cuda[name]["modes"]
        fallback = cuda_check["default"]
        assert fallback["cache"] == "UniversalTransformerCache"
        assert fallback["error"] == "(*bias): last dimension must be contiguous"
        assert fallback["mask"] == cpu[name]["modes"]["default"]["mask"]
        official = cuda_check["dynamic_full"]
        assert official["cache"] == "DynamicCache"
        assert official["tokens"] == cuda_check["no_cache"]["tokens"] == cuda_check["repository"]["tokens"]
        assert official["mask"] == cuda_check["no_cache"]["mask"] == cpu[name]["modes"]["dynamic_full"]["mask"]
        assert all(v == 0 for row in cuda_check["repository"]["max_abs_per_row"] for v in row)
    assert [(r["task"],r["batch"],r["rows"],r["width"],r["cap"]) for r in cuda["stress"]] == [
        ("Py150",9,12,1984,64), ("MeetingBank",9,12,1856,192), ("C-STANCE",5,19,549,12)]
    for block in cuda["stress"]:
        assert block["steps"] == block["cap"] and block["peak_bytes"] > 0
        assert all(len(block[k])==64 for k in ("inputs","outputs"))

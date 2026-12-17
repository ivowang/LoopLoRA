"""Small CPU Fisher checks with real adapter, RNG, score, and sketch implementations."""
import pytest
import torch
from looplora.backends import ByteTokenizer, ToyBackend, ToyLM
from looplora import fisher, shared_fisher
from looplora.training import AdapterBank, Encoded, METHODS, pack_examples
from .inkling_probes import observations, parallel


@pytest.fixture
def bank():
    torch.manual_seed(101)
    backend = ToyBackend(ToyLM(40), ByteTokenizer())
    backend.preserve_model_precision = True
    adapter = AdapterBank(backend, METHODS["shared_fisher_lora"], 3, 2.)
    adapter.start_task(8)
    with torch.no_grad():
        for p in adapter.parts():
            p.branches[0].b.uniform_(-.01, .01)
    adapter.finish_task()
    return adapter


def sample(n):
    return Encoded([1] + [4]*n + [7, 9, 2], [7, 9, 2])


@pytest.mark.parametrize("depth", [2, 3])
def test_separate_vjps(bank, depth):
    batch = pack_examples([sample(13)], 0, 'cpu')
    gens = [torch.Generator().manual_seed(110+i) for i in range(3)]
    grouped = observations(bank, batch, depth, gens, 8)
    for i, (before, after, grads, count, _) in enumerate(grouped):
        gen = torch.Generator().manual_seed(110+i)
        parts = bank.parts()
        for p in parts:
            p.prepare_output_probe(8, generator=gen)
        assert torch.equal(gen.get_state(), before)
        reference, nt = fisher.score_gradients(bank, batch, [p.probe for p in parts],
                                               device="cpu", depth=depth, generator=gen)
        for p in parts:
            p.clear_probe()
        assert nt == count == 3 and torch.equal(gen.get_state(), after)
        for u,v in zip(grads, reference, strict=True):
            torch.testing.assert_close(u,v,rtol=1.e-4,atol=1.e-5)


def test_shared_sketch(bank):
    kwargs = dict(device='cpu', depth=3, seed=174, micro_batch=1, width=8, sketch_rank=24,
                  readout_depths=[2,2,2,3,3,3])
    samples = [sample(i) for i in (11, 19, 31)]
    a = shared_fisher.calibrate_shared(bank, samples, **kwargs)
    original = [p.history.pop() for p in bank.parts()]
    b = parallel(bank, samples, **kwargs)
    assert b['forward_groups'] == 6 and b['vjps'] == 18
    for key in ('tokens','rank','tokens_by_depth','readout_passes'):
        assert a[key] == b[key]
    assert a['trace_sum'] == pytest.approx(b['trace_sum'], rel=5.e-5)
    for orig, p in zip(original, bank.parts(), strict=True):
        got, = p.history
        target = orig@orig.T
        assert float((target-got@got.T).norm()) <= 1.e-4 * float(target.norm())


def test_native_prefill_schedule():
    from .inkling_decode import groups, CAPACITY, MAX_ROWS, PREFILL
    lengths = [1856, 43, 143, 7, 1024, 1, 190, 975, 2, 15, 233] * 64
    prompts = [[1]*n for n in lengths]
    order = []
    for block, width, chunk in groups(prompts, 192):
        assert len(block) <= MAX_ROWS and width == max(lengths[i] for i in block)
        assert (width+192)*len(block) <= CAPACITY
        assert (chunk or width)*len(block) <= PREFILL
        order.extend(block)
    assert order == sorted(range(len(lengths)), key=lengths.__getitem__)


def test_generation_resume(tmp_path, monkeypatch):
    from . import inkling_decode as decode
    from types import SimpleNamespace
    rows = [dict(id=str(i), prompt="test "+str(i)) for i in range(258)]
    backend = SimpleNamespace(tokenizer=ByteTokenizer())
    token = [68, 2]
    hits = []
    def generate(backend, prompts, indices, *args):
        hits.append(len(indices))
        return [token for i in indices]
    monkeypatch.setattr(decode, "generate", generate)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid='cpu'))
    source = dict(cap=12, task='FOMC')
    args = (backend, rows, source, tmp_path, {"decoder":"test"})
    predictions, meta = decode.batch_rows(*args)
    assert [p['id'] for p in predictions] == [r['id'] for r in rows]
    assert all(p['prediction'] == 'A' and p['finish_reason'] == 'stop' for p in predictions)
    assert decode.batch_rows(*args) == (predictions, meta)
    assert hits == [128,128,2]
    with pytest.raises(ValueError, match="Changed generation batch"):
        decode.batch_rows(*args[:-1], {"decoder":"changed"})
    (tmp_path/'blocks/FOMC/0000.json.gz').write_bytes(b'bad')
    with pytest.raises(ValueError, match="Partial evaluation batch changed"):
        decode.batch_rows(*args)


@pytest.mark.parametrize("n", [1024, 1025])
def test_long_answer_softcap(n):
    from .inkling import bounded_softcap
    from .inkling_softcap_check import compute
    torch.manual_seed(101)
    x = torch.randn(n, 111, dtype=torch.bfloat16).requires_grad_()
    y = torch.randint(x.size(1), (n,))
    def head(logits):
        return torch.tanh(logits.float()/30.)*30.
    a, b = compute(head, x, y), compute(bounded_softcap(head), x, y)
    for u, v in zip(a, b, strict=True):
        assert torch.equal(u, v)


def test_inkling_pilot_provenance(tmp_path, monkeypatch):
    import json
    from experiments.ouro_crg_full_sft.common import read, write
    from . import inkling_recipe as recipe
    from .protocol import HERE
    monkeypatch.setenv('REP_ROOT', str(tmp_path))
    monkeypatch.setattr(recipe, 'transformers_sources', lambda: {'installed-model': 'native-fixture'})
    tag = 'inkling-crg'
    folder = tmp_path/'preflight'/tag
    old = HERE/'diagnostics'/'inkling'/'lookup'/tag
    for method in ('mixed','cl'):
        write(folder/f'{method}.json', read(old/f'{method}.json'))
    with pytest.raises(ValueError, match='dedicated entry'):
        recipe.verify_pilots(tag)
    for method in ('mixed','cl'):
        # The numerical fixture is immaterial here. Test entry point and hash checks only.
        path = folder/f'{method}.json'
        sample = dict(tag=tag, method=method, stage=1 if method == 'mixed' else 2,
                      restart_identical=True, merge_identical=True, initial='same')
        recipe.record_pilot(tag, method, path, sample)
    assert set(recipe.verify_pilots(tag)) == {'cl.json','mixed.json'}
    proof = json.loads((folder/'cl.json').read_text())
    proof['recipe']['code']['engine'] = 'changed'
    write(folder/'cl.json', proof)
    with pytest.raises(ValueError, match='dedicated entry'):
        recipe.verify_pilots(tag)

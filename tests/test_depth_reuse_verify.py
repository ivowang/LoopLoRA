"""The public one-command audit must fail closed on partial releases."""
import pytest

from experiments.depth_reuse import verify as v


def test_incomplete_run_never_reaches_plotting(monkeypatch):
    called = []
    def partial(*,strict):
        called.append(strict)
        return {}
    monkeypatch.setattr(v.r,'collect',partial)
    monkeypatch.setattr(v.figures,'generate',lambda *args,**kw: pytest.fail('should stop before drawing'))
    with pytest.raises(ValueError):
        v.run()
    assert called==[True]


def test_missing_or_stale_paper_block_fails(tmp_path):
    source = tmp_path/'paper.md'
    source.write_text('unrelated heading')
    with pytest.raises(ValueError):
        v.paper_check(source,'body')
    source.write_text('intro\n'+v.paper.BEGIN+'\n\nold content\n\n'+v.paper.END+'\n')
    with pytest.raises(ValueError):
        v.paper_check(source,'new content')
    assert 'old content' in source.read_text()


def test_local_receipts_use_the_exact_weight_and_generation_bytes(tmp_path):
    from hashlib import sha256
    p = tmp_path/'weights.pt'
    p.write_bytes(b'first')
    good = sha256(b'first').hexdigest()
    v.verify_file(p,good)
    p.write_bytes(b'second')
    with pytest.raises(ValueError,match='weights.pt'):
        v.verify_file(p,good)

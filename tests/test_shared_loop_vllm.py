from types import SimpleNamespace
import pytest
import torch
from torch import nn

from looplora.shared_loop.runtime import Branch
from looplora.shared_loop.vllm import Worker


class Packed(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class Attention(nn.Module):
    def __init__(self, ink):
        super().__init__()
        self.q_size, self.kv_size = 8, 4
        self.split_sizes = (8, 1, 2, 3, 4, 4)
        self.ink = ink
        if ink:
            self.qkvr = nn.Linear(7, sum(self.split_sizes), bias=False)
        else:
            self.qkv_proj = Packed(7, 16, bias=False)

    def _project(self, q, k, v):
        return (q @ self.qkvr.weight[:8].T, None, None, None, k.clone(), v @ self.qkvr.weight[-4:].T)

    def forward(self, x, **kwargs):
        if self.ink:
            q, _, _, _, _, v = self._project(x, x, 2*x)
        else:
            q, _, v = self.qkv_proj(x)[0].split((8, 4, 4), dim=-1)
        return q, v


@pytest.mark.parametrize("ink", [True, False])
@pytest.mark.parametrize("kind", ["lag", "now2", "depth"])
@torch.no_grad()
def test_worker_inline_projection_and_cache(ink, kind):
    torch.manual_seed(4)
    d = 3 if ink else 4
    attn = Attention(ink)
    core = SimpleNamespace(layers=[SimpleNamespace(attn=attn, self_attn=attn)], total_ut_steps=d)
    model = SimpleNamespace(model=core, text_config=SimpleNamespace(loop_core_layers=range(1), num_loop_passes=d))
    arrays = [torch.randn(n, d, 7) for n in [27, 2, 2, 9]]
    base = [[attn(x) for x in batch.unbind(1)] for batch in arrays]
    state, modules = {}, {}
    for i, (k, out) in enumerate([("q_proj", 8), ("v_proj", 4)]):
        branch = Branch(7, out, 5, kind, 11*1009+i, "cpu")
        nn.init.normal_(branch.b0)
        nn.init.normal_(branch.b1)
        state["core.0."+k] = branch.state_dict()
        modules[k] = branch
    w = Worker(model, "inkling" if ink else "ouro", d, kind, 11, 5)
    w.load(dict(layers=state, seed=11, kind=kind, rank=5))
    key = "pass_idx" if ink else "current_ut"
    for seq, values in zip(arrays, base):
        prev = [None, None]
        for i, x in enumerate(seq.unbind(1)):
            q, v = attn(x, **{key:i})
            for j, (obs, (k, branch)) in enumerate(zip([q, v], modules.items())):
                delta, prev[j] = branch(x*2 if ink and j else x, prev[j])
                torch.testing.assert_close(obs, values[i][j]+delta)
    stats = w.check()
    assert stats["forwards"] == 4 and stats["tokens"] == 40
    with pytest.raises(RuntimeError):
        attn(arrays[0][:, 0], **{key:1})
    attn(arrays[0][:, 0], **{key:0})
    with pytest.raises(RuntimeError):
        w.load(dict(layers=state, seed=11, kind=kind, rank=5))

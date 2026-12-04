import torch
from torch import nn

from looplora.adapters import AdaptedLinear, Basis
from looplora.sd_lora import SDLoRAAdapter


def test_static_fold_updates_only_selected_output_slices():
    torch.manual_seed(3)
    base = nn.Linear(5, 8)
    layer = AdaptedLinear(base, Basis("static", 4), lambda: 1, (("q", 1, 3), ("v", 5, 7)),
                          part_type=SDLoRAAdapter)
    x = torch.randn(2, 4, 5)
    base_output = base(x)
    base_weight = base.weight.detach().clone()
    first = nn.Parameter(torch.zeros(1))
    layer.start_task(2, amplitude=first)
    torch.testing.assert_close(layer(x), base_output, atol=0, rtol=0)
    with torch.no_grad():
        first.fill_(0.8)
    layer.finish_task()
    learned = layer(x)
    untouched = [0, 3, 4, 7]
    torch.testing.assert_close(learned[..., untouched], base_output[..., untouched], atol=0, rtol=0)
    assert not torch.equal(learned[..., 1:3], base_output[..., 1:3])
    layer.set_folded(True)
    torch.testing.assert_close(layer(x), learned)
    torch.testing.assert_close(base.weight, base_weight, atol=0, rtol=0)
    layer.set_folded(False)
    torch.testing.assert_close(layer(x), learned, atol=0, rtol=0)

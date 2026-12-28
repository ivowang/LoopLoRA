"""Test depth views and active autograd without flash kernels or CUDA."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looplora.depth_reuse import ReuseLinear
from looplora.inflora_layer import InfLoRALinear
from experiments.depth_reuse.packed import occurrence, check_root


@pytest.mark.parametrize('dynamic',[False, True])
def test_phase_slices_and_gradient(dynamic):
    torch.manual_seed(10)
    base=nn.Linear(8,8,bias=False)
    layer=ReuseLinear(base,lambda:d+1) if dynamic else InfLoRALinear(base)
    a=torch.randn(4,3,8) if dynamic else torch.randn(3,8)
    layer.start_task(a)
    layer.output_factor.data.normal_()
    layer.finish_task()
    layer.start_task(a*0.2)
    layer.output_factor.data.normal_()
    x=torch.randn(11,8,requires_grad=True)
    views=[occurrence(layer,i) for i in range(4)]
    direct,packed=[],[]
    for d,v in enumerate(views):
        direct.append(layer(x))
        packed.append(F.linear(x,v.base.weight)+v.parts['all'](x,1))
    assert torch.equal(torch.stack(direct),torch.stack(packed))
    gx,gb=torch.autograd.grad(torch.stack(direct).square().mean(),(x,layer.output_factor))
    px,pb=torch.autograd.grad(torch.stack(packed).square().mean(),(x,layer.output_factor))
    torch.testing.assert_close(gx,px)
    torch.testing.assert_close(gb,pb)


def test_path_separation(tmp_path):
    with pytest.raises(ValueError):
        check_root(tmp_path/'native','ouro-trace')
    with pytest.raises(ValueError):
        check_root(tmp_path/'my-packed-outputs','ouro-crg')
    check_root(tmp_path/'my-packed-outputs','ouro-trace')

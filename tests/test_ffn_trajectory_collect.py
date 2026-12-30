import subprocess
import unittest
from types import SimpleNamespace

import torch

from experiments.ffn_trajectory import core
from experiments.ffn_trajectory.collect import Collector


class Collected(unittest.TestCase):
    def test_run_script_and_direction_derivative(self):
        subprocess.run(['bash','-n','experiments/ffn_trajectory/run.sh'],check=True)
        b = SimpleNamespace(valid=torch.tensor([0,1,2,4,5]),past=core.past([3,2]))
        bundle = Collector(1, 7, 8, True, 'cpu')
        hook = bundle.start(b)
        inputs = torch.randn(4,6,7)
        outputs = torch.randn(4,6,8)
        for d in range(4):
            val=outputs[d].clone()
            hook(0,d,inputs[d],val)
        grad = torch.randn(6,8)
        (val*grad).sum().backward()
        bundle.check()
        z = inputs[:,b.valid]
        for i in range(2):
            if i:
                z= torch.stack([z[t,b.past[t]] for t in range(3)]+[z[3]])
            torch.testing.assert_close(bundle.m[i,0],core.moments(z))
            ref = torch.einsum('th,dtj->jhd',grad[b.valid],z)
            torch.testing.assert_close(bundle.g[i,0],ref)
        self.assertEqual(bundle.count,5)
        self.assertAlmostEqual(float(bundle.y[0]),float(outputs[3,b.valid].square().sum()/8),places=5)

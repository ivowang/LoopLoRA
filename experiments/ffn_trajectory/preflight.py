"""Read-only compatibility check. No evaluation, gradients or fitted outputs."""
import sys
import torch

from .runtime import Frozen, TAGS, weights, splits


def main(tag):
    if torch.cuda.is_available():
        net = Frozen(tag)
        for k in (1,len(net.data)-1):
            print(net.activate(k))
            print(net.parity(k))
        print("allocated MiB",torch.cuda.max_memory_allocated()//2**20)
    else:
        from experiments.inflora_scaling import protocol
        data = splits(tag,protocol.plan(tag,256000))
        print(tag,list(map(lambda r:len(r[2]),data)))
        for k in range(1,len(data)+1):
            factors,key,_ = weights(tag,k)
            assert all(len(x['updates'])==1 for x in factors.values())
            print(tag,k,key[:8])


if __name__ == '__main__':
    main(sys.argv[1])

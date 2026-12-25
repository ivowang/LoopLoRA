"""Split a batch across two isolated single-device replicas, sum in the original order.

The secondary process receives current FP32 trainable weights and a suffix of
already-formed microbatches. It never advances a parameter, optimizer, or
history. Only the primary process owns train.run and writes committed state.
"""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import math
import multiprocessing
import os
import traceback
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from looplora.training import _autocast, microbatches, readout_losses
from . import train
from .check import load
from .learn import Trainer, grads, replay_steps, restore_vector, retain_layers
from .prefix import load_backend, load_prefix, root


def split_at(num):
    if num <= 0:
        raise ValueError("Empty batch")
    return (num+1)//2


def layout(t):
    tensors = list(t.e.params)+t.cs
    if any(v.dtype != torch.float32 for v in tensors):
        raise ValueError("Expected FP32 trainable weights")
    return train.digest([t.order,list(t.e.layers),t.e.depth,[list(v.shape) for v in tensors]])


def rng(device):
    return (torch.get_rng_state(),torch.cuda.get_rng_state(device) if device.type=="cuda" else None)


def unchanged(before,device):
    for a,b in zip(before,rng(device),strict=True):
        if a is not b and not torch.equal(a,b):
            raise ArithmeticError("Stochastic microbatches cannot be split")


def backward(t,group,count,retain):
    batch = t.pack(group)
    with (retain_layers(t.backend.model.model.layers,batch.ids.numel(),retain)
          if retain else nullcontext()):
        with _autocast(t.e.bank,t.device):
            loss,_ = readout_losses(t.backend,batch,t.e.depth,0.)
        (loss/count).backward()
    return loss.detach()


def suffix(t,items,denominator,retain,weights):
    before = rng(t.device)
    tensors = list(t.e.params)+t.cs
    restore_vector(torch.from_numpy(weights).to(t.device),tensors)
    results = []
    with replay_steps(t.backend):
        for group in items:
            t.zero_grad()
            loss = backward(t,group,denominator,retain)
            results.append((float(loss),grads(tensors).detach().cpu().numpy()))
    unchanged(before,t.device)
    return results


class OrderedTrainer(Trainer):
    def __init__(self,*args,peer,starts=(),**kwargs):
        super().__init__(*args,**kwargs)
        self.peer = peer
        self.starts = set(starts)
        self.pending_check = True
        self.first = True
        self.check_now = False
        self.calls = self.sent = 0
        self.source = train.sha(__file__)
        if layout(self)!=peer.layout:
            raise ValueError("Different replica parameter order")

    def groups(self,rows):
        cfg = self.e.cfg
        return list(microbatches(rows,cfg["micro_rows"],cfg["microbatch_tokens"]))

    def step(self,rows,*,compare=False):
        state = self.e.opt.state.get(self.e.params[0],{})
        g = int(state.get("step",0))+1
        if g in self.starts or g%250==0:
            self.pending_check = True
        self.sent = 0
        self.check_now = bool(compare or self.first or g in self.starts or g%250==0 or
                              (self.pending_check and len(self.groups(rows))>1))
        step = super().step(rows,compare=False)
        if self.check_now and self.sent:
            self.pending_check = False
        first,self.first = self.first,False
        return dict(step,peer_micro=self.sent,ordered_sha=self.source,ordered_check=self.check_now,
                    ordered_start=first,ordered_pair=getattr(self.peer,"pair","local"))

    def differentiate(self,rows,*,retain=0):
        # Check the bits of all aggregated gradients before clipping, AdamW,
        # or writing the signed history. The reference uses full recomputation.
        if self.check_now:
            before = rng(self.device)
            with torch.random.fork_rng(devices=[self.device] if self.device.type=="cuda" else []):
                baseline = super().differentiate(rows)
                reference = grads(self.e.params+self.cs).view(torch.uint8)
                unchanged(before,self.device)
        result = self.distributed(rows,retain)
        if self.check_now and (result!=baseline or result["ce"].hex()!=baseline["ce"].hex() or
                not torch.equal(reference,grads(self.e.params+self.cs).view(torch.uint8))):
            raise ArithmeticError("Ordered microbatches changed the batch CE or gradient bits")
        return result

    def distributed(self,rows,retain):
        groups = self.groups(rows)
        if len(groups)<2:
            return super().differentiate(rows,retain=retain)
        before = rng(self.device)
        self.zero_grad()
        count = sum(len(e.target_ids) for e in rows)
        cut = split_at(len(groups))
        params = list(self.e.params)+self.cs
        vector = parameters_to_vector(params).detach().cpu().numpy()
        self.calls += 1
        self.peer.send((self.calls,groups[cut:],count,retain,vector))
        losses = []
        with replay_steps(self.backend):
            for group in groups[:cut]:
                losses.append(backward(self,group,count,retain))
        received, pieces = self.peer.receive()
        if received!=self.calls or len(pieces)!=len(groups)-cut:
            raise ValueError("Stale or incomplete replica reply")
        widths = [p.numel() for p in params]
        with torch.no_grad():
            for value,array in pieces:
                if array.shape!=(sum(widths),) or array.dtype!=np.float32:
                    raise ValueError("Replica gradient does not match the parameter layout")
                losses.append(losses[0].new_tensor(value))
                flat = torch.from_numpy(array).to(self.device)
                for p,grad in zip(params,flat.split(widths),strict=True):
                    p.grad.add_(grad.view_as(p))
        self.sent = len(pieces)
        ce = float(torch.stack(losses).sum())/count
        if not math.isfinite(ce) or ce<0:
            raise ArithmeticError("Invalid CE")
        unchanged(before,self.device)
        return dict(ce=ce,micro=len(groups),tokens=count)


def serve(pipe,tag,n,cpus):
    try:
        if cpus:
            os.sched_setaffinity(0,set(cpus))
        from experiments.inflora_scaling import engine
        info,native = load_prefix(tag,n)
        if engine.identity(tag)!=info["dependencies"]:
            raise ValueError("Unexpected environment on peer")
        with load_backend(tag) as backend:
            replica = load(tag,backend,native)
            pipe.send(("ready",layout(replica),train.sha(__file__)))
            while True:
                job = pipe.recv()
                if job is None:
                    return
                ordinal,*inputs = job
                result = suffix(replica,*inputs)
                replica.e.check_base()
                pipe.send((ordinal,result))
    except (BrokenPipeError,EOFError):
        return
    except Exception:
        pipe.send(("error",traceback.format_exc()))
        raise
    finally:
        pipe.close()


class Client:
    def __init__(self,pipe):
        self.pipe = pipe
        self.send = pipe.send
        status,self.layout,source = self.receive()
        if status!="ready" or source!=train.sha(__file__):
            raise ValueError("Peer startup mismatch")

    def receive(self):
        if not self.pipe.poll(900):
            raise TimeoutError("Peer reply timed out")
        packet = self.pipe.recv()
        if packet[0]=="error":
            raise RuntimeError(packet[1])
        return packet


@contextmanager
def secondary(tag,n,gpu,cpus):
    primary = os.environ.get("CUDA_VISIBLE_DEVICES","")
    if primary not in tuple("0123") or gpu not in tuple("0123") or gpu==primary:
        raise ValueError("Assign two distinct local GPUs in 0–3")
    ctx = multiprocessing.get_context("spawn")
    lead,other = ctx.Pipe()
    worker = ctx.Process(target=serve,args=(other,tag,n,cpus))
    with patch.dict(os.environ,CUDA_VISIBLE_DEVICES=gpu):
        worker.start()
    other.close()
    try:
        client = Client(lead)
        client.pair = primary+"+"+gpu
        yield client
    finally:
        try:
            lead.send(None)
        except (BrokenPipeError,EOFError):
            pass
        lead.close()
        worker.join(25)
        if worker.is_alive():
            worker.terminate()
            worker.join()


def run(tag,n,peer_gpu,peer_cpus=None,stop=0,retain=0):
    from experiments.inflora_scaling import engine, protocol
    path = root()/"ours"/tag/str(n)
    if not (path/"tip.json").is_file() or (path/"complete.json").exists():
        raise ValueError("Only resume an unfinished, previously checked run")
    starts = [end+1 for end in protocol.plan(tag,n).ends]
    with ExitStack() as stack:
        def restore(name,backend,native,extra=None,mode="ours"):
            # Same construction as check.load plus the optional execution path.
            if name!=tag or extra is None or mode!="ours":
                raise ValueError("Unexpected parallel restore")
            steps = {int(st["step"]) for st in native["optimizer"]["state"].values()}
            if len(steps)!=1 or (stop and not max(steps)<stop<=starts[-1]-1):
                raise ValueError("Requested stop is outside the remaining optimizer steps")
            client = stack.enter_context(secondary(tag,n,peer_gpu,peer_cpus))
            e = engine.Learner(name,backend,mixed=True)
            e.restore(native)
            return OrderedTrainer(e,extra,mode=mode,peer=client,starts=starts)

        with patch.object(train,"load",restore):
            train.run(tag,n,"ours",stop=stop,retain=retain)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag",choices=["inkling-trace","ouro-trace"])
    parser.add_argument("n",type=int)
    parser.add_argument("--peer-gpu",required=True)
    parser.add_argument("--peer-cpus",nargs="+",type=int)
    parser.add_argument("--stop",type=int,default=0)
    parser.add_argument("--retain",type=int,default=0)
    run(**vars(parser.parse_args()))

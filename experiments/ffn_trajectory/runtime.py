"""Reconstruct the exact frozen Fisher Q/V and split execution at the third loop."""
from contextlib import AbstractContextManager
from functools import lru_cache
from itertools import accumulate
from types import SimpleNamespace
import hashlib
import json
import os
from pathlib import Path
import unicodedata

import torch
from torch.nn import functional as F

from experiments.long_training_retention.catalog import digest, sha, require
from experiments.depth_reuse import scores as refs, ledger, deploy
from experiments.loop_correction.deploy import hash_projection
from . import core


HERE = Path(__file__).resolve().parent
TAGS = ('ouro-crg', 'ouro-trace')


def root():
    return Path(os.environ['TRAJECTORY_ROOT'])


def jsonfile(p):
    return json.loads(p.read_text())


def write_json(p, data):
    from experiments.ouro_crg_full_sft.common import atomic
    with atomic(p) as tmp:
        tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False, separators=(',',':'))+"\n")


def signature(*modules):
    return digest({name:sha(HERE/f'{name}.py') for name in ('runtime','core',*modules)})


@lru_cache(maxsize=2)
def base_rows(tag):
    if tag == 'ouro-crg':
        return refs.existing('fisher')
    require(tag == 'ouro-trace', 'Unknown tag')
    record = ledger.load(ledger.ROOT/'trace/fisher-scores.json.gz')
    refs.verify('trace','fisher',record)
    return record['scores']['cells']


def weights(tag, k):
    """Return Q/V factors and both pre- and post-merge reference hashes."""
    if tag not in TAGS or not 1 <= k <= len(ledger.END[tag]):
        raise ValueError("Not a task exit")
    ref = next(row for row in base_rows(tag) if row['k']==k)
    if tag == 'ouro-crg':
        from experiments.loop_correction.deploy import checkpoint
        from experiments.depth_reuse.reference import convert
        state, key = checkpoint('fisher',tag,256000,k)
        state = convert(state, 'fisher')
    else:
        folder = Path(os.environ['DEPTH_REUSE_ROOT'])/tag/'256000/fisher'
        stage = jsonfile(folder/f'stage-{k}.json')
        path = folder/f'stage-{k}.pt'
        key = sha(path)
        require(stage['stage']==k and stage['weights']==key and stage['source']=='packed'
                and stage['signature']==refs.REFERENCE_MANIFEST['trace','fisher'], 'Wrong TRACE path')
        state = torch.load(path,map_location='cpu',weights_only=True)
    require(key==ref['model'] and len(state)==48, 'Fisher fingerprint differs')
    return state,key,ref['projection_sha256']


def splits(tag, plan):
    from experiments.inflora_scaling.protocol import inputs
    require(plan.key==ledger.SCHEDULE[tag] and list(plan.ends)==ledger.END[tag], 'Wrong 256k stream')
    pools = inputs(tag,'train')
    result = []
    for k,(rows,cal) in enumerate(zip(pools,plan.cal,strict=True),1):
        keys = [' '.join(unicodedata.normalize('NFKC',r['prompt']).split()) for r in rows]
        result.append(core.split(k,keys,cal))
    return result


class Batch:
    def __init__(self, rows, packed, pad, device='cuda', shuffle=True):
        self.lengths = [len(r.ids)-1 for r in rows]
        self.past = core.past(self.lengths,device) if shuffle else None
        self.ids = self.mask = None
        if packed:
            self.ids = torch.tensor([t for r in rows for t in r.ids[:-1]],device=device)
            self.valid = torch.arange(self.ids.numel(),device=device)
            offsets = [0,*accumulate(self.lengths)]
            self.cu = torch.tensor(offsets,device=device,dtype=torch.int32)
            self.local = torch.tensor([p for n in self.lengths for p in range(n)],device=device)
        else:
            from looplora.training import pack_examples
            batch = pack_examples(rows,pad,device)
            self.ids, self.mask = batch.ids,batch.attention
            offsets = [i*self.ids.shape[1] for i in range(len(rows))]
            self.valid = torch.tensor([s+i for s,n in zip(offsets,self.lengths) for i in range(n)],device=device)
        pred = [i for start,n,r in zip(offsets,self.lengths,rows)
                for i in range(start+n-len(r.target_ids),start+n)]
        self.pos = torch.tensor(pred,device=device)
        self.gold = torch.tensor([t for r in rows for t in r.target_ids],device=device)


class Watch(AbstractContextManager):
    def __init__(self, layers, fn, rounds, start=0):
        self.layers, self.fn, self.rounds, self.start = layers,fn,rounds,start
        self.handles = []
        self.n = 0

    def hook(self,i):
        def observe(module, args, value):
            d,j = divmod(self.n, len(self.layers))
            if j != i or d >= self.rounds:
                raise ValueError('FFN calls out of order')
            self.n += 1
            return self.fn(i,d+self.start,args[0],value)
        return observe

    def __enter__(self):
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.mlp.down_proj.register_forward_hook(self.hook(i)))
        return self

    def __exit__(self, exc, value, tb):
        for h in self.handles:
            h.remove()
        if exc is None and self.n != self.rounds*len(self.layers):
            raise ValueError('Incomplete down projection calls')


@torch.inference_mode(False)
def frozen_parameter(w):
    """The shared deploy fold runs in inference mode. Backward must save normal tensors."""
    return torch.nn.Parameter(w.detach().clone(), requires_grad=False)


class Frozen:
    def __init__(self,tag):
        from experiments.inflora_scaling import protocol as p, engine
        require(os.environ['CUDA_VISIBLE_DEVICES'] in tuple('0123') and torch.cuda.device_count()==1,
                'One local GPU from 0-3 required')
        self.tag = tag
        self.packed = tag=='ouro-trace'
        self.plan = p.plan(tag,256000)
        self.ids = splits(tag,self.plan)
        self.backend = engine.old.initialize(tag)
        engine.validate_model(self.backend)
        self.backend.model.eval().requires_grad_(False)
        self.data = engine.train_data(tag, self.backend)
        self.inner = self.backend.model.model
        self.layers = self.inner.layers
        self.pad = self.backend.tokenizer.pad_token_id
        self.base = {t.name:getattr(t.parent,t.attribute).weight for t in self.backend.targets()}
        self.current = None
        if self.packed:
            from experiments.peft_replication import ouro
            require(sha(ouro.__file__)==ledger.PACKED, 'Changed packed implementation')
            self.gu = [torch.cat([m.mlp.gate_proj.weight,m.mlp.up_proj.weight]) for m in self.layers]
            self.cos,self.sin = [a.flatten(0,1).contiguous() for a in self.inner.rotary_emb(
                self.inner.embed_tokens.weight,torch.arange(2048,device='cuda')[None])]
        require(all(m.mlp.down_proj.weight.shape==(2048,5632) for m in self.layers),
                'Unexpected down projection')

    @torch.no_grad()
    def activate(self,k):
        if k==self.current:
            return self.identity
        state,key,expected = weights(self.tag,k)
        h = hashlib.sha256()
        for t in self.backend.targets():
            ws = deploy.fold(self.base[t.name],state[t.name])
            hash_projection(h,t.name,ws)
            getattr(t.parent,t.attribute).weight = frozen_parameter(ws[0])
        require(h.hexdigest()==expected,'Q/V merge differs from published vLLM')
        if self.packed:
            self.view = []
            for m,gu in zip(self.layers,self.gu,strict=True):
                att = m.self_attn
                # Exactly zero residual. Frozen Q/V have already been folded into the base.
                def empty(x,_):
                    return 0.
                q = SimpleNamespace(parts={'all':empty})
                v = SimpleNamespace(base=att.v_proj,parts={'all':empty})
                av = SimpleNamespace(q_proj=q,v_proj=v,o_proj=att.o_proj)
                layer = SimpleNamespace(self_attn=av,mlp=m.mlp,
                    input_layernorm=m.input_layernorm,input_layernorm_2=m.input_layernorm_2,
                    post_attention_layernorm=m.post_attention_layernorm,
                    post_attention_layernorm_2=m.post_attention_layernorm_2)
                self.view.append((layer,(torch.cat([att.q_proj.weight,att.k_proj.weight]),gu)))
        self.current = k
        self.identity = dict(tag=self.tag, stage=k, model=key, projection=expected)
        return self.identity

    def examples(self,k,ids):
        return [self.data[k-1][i] for i in ids]

    def pieces(self,rows, *, calibration=False):
        from looplora.training import microbatches
        if calibration:
            return microbatches(rows,8,2048)
        if self.packed:
            from experiments.peft_replication.ouro import PackedOuro
            return PackedOuro.pieces(None,rows)
        return [rows]

    def batch(self,rows,shuffle=False):
        return Batch(rows,self.packed,self.pad,shuffle=shuffle)

    def hidden(self,b,rounds,h=None):
        if not self.packed:
            if h is None:
                return self.backend.hidden(b.ids,b.mask,rounds)
            return self.backend.hidden_from_embeds(h,b.mask,(rounds,))[0]
        from experiments.peft_replication.ouro import _block, _Norm
        if h is None:
            h = self.inner.embed_tokens(b.ids)
        args = (self.cos[b.local],self.sin[b.local],b.cu,max(b.lengths))
        for _ in range(rounds):
            for layer,w in self.view:
                h = _block(h,layer,w,*args)
            h = _Norm.apply(h,self.inner.norm.weight)
        return h

    def logits(self,b,h):
        return self.backend.project(h.reshape(-1,h.shape[-1]).index_select(0,b.pos)).float()

    def loss(self,b,h):
        return F.cross_entropy(self.logits(b,h),b.gold,reduction='sum')

    @torch.no_grad()
    def parity(self,k):
        rows = self.examples(k,self.ids[k-1][2][:4])
        b = self.batch(next(iter(self.pieces(rows,calibration=True))))
        full = self.hidden(b,4)
        split = self.hidden(b,1,self.hidden(b,3))
        require(torch.equal(full,split),'Separate D3 and D4 differ')
        return dict(tokens=len(b.gold),ce=float(self.loss(b,split))/len(b.gold),exact=True)

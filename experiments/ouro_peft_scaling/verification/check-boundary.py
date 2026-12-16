"""Check one uninterrupted 7,501-8,500 interval against the published and resumed states."""
import os
from pathlib import Path

import torch

from experiments.ouro_crg_full_sft.common import digest, environment, log, read, sha, verify_model
from experiments.ouro_crg_full_sft.model import encoded, load
from experiments.ouro_peft_order.train import factors, hashes, update
from experiments.ouro_peft_scaling.continuity import moments, tensor_key
from experiments.ouro_peft_scaling.prefix import check_initial
from experiments.ouro_peft_scaling.protocol import (
    BOUNDARY, CONFIG, DEPTH, MIX, SEED, identity, inputs, locations, plan, require, run, signature,
)
from experiments.ouro_peft_scaling.train import restore_mixed
from looplora.training import AdapterBank, METHODS

def checkpoint(step):
    rec, path, _, resume = locations(MIX, step)
    meta = read(rec)
    saved = torch.load(resume, weights_only=True, map_location='cpu')
    require(meta['step'] == saved['step'] == step and meta['sha256'] == sha(path)
            and meta['resume'] == sha(resume) and meta['branches'] == hashes(saved['bank'])
            and meta['signature'] == saved['signature'] == signature(MIX, identity(env, original=step<=BOUNDARY)),
            f'Invalid {step} state')
    return meta, saved

require(os.environ['CUBLAS_WORKSPACE_CONFIG'] == CONFIG['cublas_workspace'], 'cuBLAS config')
torch.use_deterministic_algorithms(True)
torch.manual_seed(SEED)
verify_model()
env = environment()
check_initial(run(), run().parent/'logs')
start=BOUNDARY-500
prev, state = checkpoint(start)
model=load(DEPTH, training=True)
model.model.requires_grad_(False)
bank = AdapterBank(model,METHODS['lora'],DEPTH,2.)
data = {t: encoded(model.tokenizer, rows) for t, rows in inputs('train').items()}
stream = plan(MIX)
bank.restore(state['bank'])
params, opt = restore_mixed(bank,state,start)
torch.set_rng_state(state['cpu'])
torch.cuda.set_rng_state(state['cuda'])
del state
log('uninterrupted_start', step=start, source=prev['resume'], code=sha(Path(__file__)))
for last in [BOUNDARY,BOUNDARY+500]:
    meta, expected = checkpoint(last)
    require(prev['sha256']==meta['parent'],'Bad chain')
    measured=[]
    for g,b in enumerate(stream[last-500:last], last-499):
        group=[data[task][j] for task,j in b]
        nt=sum(len(r.target_ids) for r in group)
        values=update(bank,group,nt,params,opt,1)
        row=dict(step=g, batch=digest(b), tokens=nt,examples=len(b), **values,
                 padded=len(b)*max(len(r.ids) for r in group),unpadded=sum(len(r.ids) for r in group))
        measured.append(row)
        require(row==meta['updates'][len(measured)-1],f'Divergence at {g}')
        if g%100==0:
            log('checked',step=g)
    # The reference tensors are only compared. No restore or reseeding at step 8,000.
    require(len(measured)==len(meta['updates'])==500 and hashes(factors(bank))==meta['branches'],
            'Weights differ')
    key=moments(opt.state_dict())
    require(key==moments(expected['optimizer']), 'AdamW state differs')
    rng=[tensor_key(torch.get_rng_state()),tensor_key(torch.cuda.get_rng_state())]
    require(rng==[tensor_key(expected[k]) for k in ('cpu','cuda')], 'RNG differs')
    log('matched',step=last,updates=digest(measured),branches=meta['branches'],optimizer=key,rng=rng)
    prev=meta
log('uninterrupted_complete',step=last,updates=1000)

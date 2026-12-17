"""Diagnostics for native vs packed Ouro BF16, not used to pick scores or tune training."""
import torch
from torch.nn import functional as F
from .engine import Engine, initialize, train_data
from .protocol import plan, root, check
from looplora.training import pack_examples, readout_losses, microbatches
from looplora.fisher import score_gradients
from experiments.ouro_crg_full_sft.common import write, log
from unittest.mock import patch


def compare(a, b):
    q = a.double().flatten()
    k = b.double().flatten()
    return dict(cosine=float(F.cosine_similarity(q,k,dim=0)),
                relative=float((q-k).norm()/k.norm()), maximum=float((q-k).abs().max()))


def inspect():
    tag = 'ouro-trace'
    backend = initialize(tag)
    backend.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    data = train_data(tag,backend)
    e = Engine(tag,False,backend)
    e.activate()
    plans = (plan(tag,"cl512"),plan(tag,"mixed"))
    results = {}
    for joint,idx in ((0,1),(0,20981),(1,1),(1,16144)):
        group = [data[t][j] for t,j in plans[joint].batches[idx-1]]
        n = sum(len(ex.target_ids) for ex in group)
        scores, gradients, sizes = {}, {}, {}
        for version in ("native","same_split","packed","repeat"):
            micro = microbatches(group,16,8192) if version=="native" else e.fast.pieces(group)
            e.opt.zero_grad(set_to_none=True)
            total, sizes[version] = 0., []
            for piece in micro:
                sizes[version].append(len(piece))
                if version in ("native","same_split"):
                    batch = pack_examples(piece,backend.tokenizer.pad_token_id,"cuda")
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        loss = readout_losses(backend,batch,4,0.)[0]/n
                else:
                    loss = e.fast.loss(piece)/n
                loss.backward()
                total += loss.item()
            scores[version]=total
            gradients[version]=torch.cat([v.grad.flatten() for v in e.params]).cpu()
        check(torch.equal(gradients["packed"],gradients["repeat"]) and scores["packed"]==scores["repeat"],
              "Packed repetition")
        out = dict(scores=scores, sizes=sizes, grad={k:compare(gradients["packed"],gradients[k])
                                                    for k in ("native","same_split","repeat")})
        key = f'{plans[joint].arm}-{idx}'
        results[key] = out
        log("diagnostic",key=key,**out)
    a,b = data[1][2].ids,data[2][3].ids
    with torch.no_grad():
        def hidden(x,y):
            return e.fast.forward(torch.tensor(x+y,device="cuda"),[len(x),len(y)],4)
        orig=hidden(a,b)
        swap=hidden(b,a)
        results['independent']=torch.equal(orig[len(a):],hidden([1]*len(a),b)[len(a):])
        results['permutation']=torch.equal(orig,torch.cat([swap[len(b):],swap[:len(b)]]))
        check(results['independent'] and results['permutation'], "Cross-example dependence")
    e.bank.finish_task()
    backend.model.eval()
    for task in (0,4):
        batch = pack_examples(data[task][:4],backend.tokenizer.pad_token_id,'cuda')
        def probes(packed):
            gen = torch.Generator(device='cuda').manual_seed(101*1009+8)
            for part in e.bank.parts():
                part.prepare_output_probe(8,generator=gen)
            with patch.object(backend,'hidden',e.fast.calibration_hidden if packed else backend.hidden):
                g, n = score_gradients(e.bank,batch,[p.probe for p in e.bank.parts()],device='cuda',
                                       depth=4,generator=gen)
            for part in e.bank.parts():
                part.clear_probe()
            return torch.cat([t.flatten() for t in g]).cpu()
        a,b,c = probes(False),probes(True),probes(True)
        check(torch.equal(b,c),"Probe reproducibility")
        results[f"sampled_probe_{task}"]=compare(b,a)
    write(root()/'preflight'/tag/'precision.json',results)
    log("diagnostic_complete",independent=results['independent'])


if __name__ == '__main__':
    inspect()

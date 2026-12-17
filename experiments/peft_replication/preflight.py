"""Restart, history, very long inputs and merge checks. Never exports adapters for training."""
import argparse
import io
import time
import torch

from experiments.ouro_crg_full_sft.common import log, write
from experiments.ouro_peft_order.replay import merge
from experiments.ouro_peft_order.train import factors
from .protocol import check, plan, root, TAGS, inputs
from .engine import Engine, hashes, initialize, train_data


def pilot(tag, mixed):
    start = time.monotonic()
    backend = initialize(tag)
    data = train_data(tag, backend)
    p = plan(tag, "mixed" if mixed else "cl512")
    e = Engine(tag, mixed, backend)
    torch.cuda.reset_peak_memory_stats()
    def ex(i):
        return [data[t][k] for t,k in p.batches[i-1]]
    first = e.activate()
    reports = []
    def update(group):
        s = time.monotonic()
        metrics = e.update(group)
        log("pilot_update", **metrics, elapsed=time.monotonic()-s)
        reports.append(metrics)
        return hashes(factors(e.bank))
    base = update(ex(1))
    cal = []
    if not mixed:
        cal.append(e.calibrate(data[0][:5]))
        check(hashes(factors(e.bank))==base, "Calibration changed adapters")
        e.activate()
        update(ex(next(iter(p.ends))+1))
    buf = io.BytesIO()
    torch.save(e.snapshot(),buf)
    pos = 2 if mixed else list(p.ends)[0]+2
    a = update(ex(pos))
    before = [t.grad.detach().cpu() for t in e.params]
    buf.seek(0)
    e.restore(torch.load(buf,weights_only=True,map_location='cpu'))
    b = update(ex(pos))
    check(a==b and reports[-1]==reports[-2] and all(torch.equal(x,y.grad.cpu()) for x,y in zip(before,e.params)),
          "Update changed after restoring")
    if mixed:
        ix = {'ouro-trace':16144,'inkling-crg':25687,'inkling-trace':16200}[tag]
    else:
        ix = {'ouro-trace':20981,'inkling-crg':24309,'inkling-trace':21428}[tag]
    last = update(ex(ix))
    if not mixed:
        check(last[:1]==base and reports[-1]['reg']>0, "History isolation")
        stress = sorted(data[2 if tag.endswith('trace') else 4],key=lambda e:-len(e.ids))[:e.cal_batch]
        cal.append(e.calibrate(stress))
    e.check_base()
    weights = factors(e.bank)
    e.bank.set_folded(True)
    merged = {key:layer._merged_base.cpu().clone() for key,layer in e.bank.layers.items()}
    backend.model.eval()
    dev = inputs(tag,'dev')[0][0]
    from looplora.training import prompt_ids
    ids = torch.tensor([prompt_ids(backend.tokenizer,dev['prompt'],2036)],device='cuda')
    def generate():
        return backend.generate(ids,torch.ones_like(ids),e.depth,4).cpu()
    text = generate()
    for target in list(backend.targets()):
        setattr(target.parent,target.attribute,getattr(target.parent,target.attribute).base)
    merge(backend,weights,e.stage)
    for target in backend.targets():
        check(torch.equal(merged[target.name],getattr(target.parent,target.attribute).weight.cpu()),"Fold")
    check(torch.equal(text,generate()), "Changed generation on merge")
    stats = dict(tag=tag, method='mixed' if mixed else 'cl', initial=first, stage=e.stage, batches=reports,
                 stress_step=ix, calibration=cal, restart_identical=True, merge_identical=True,
                 generated=text.tolist(), seconds=time.monotonic()-start, peak=torch.cuda.max_memory_allocated())
    write(root()/'preflight'/tag/(stats['method']+'.json'),stats)
    log("verified", tag=tag, mixed=mixed, seconds=stats['seconds'], peak=stats['peak'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('tag',choices=TAGS)
    cli.add_argument('method',choices=['mixed','cl'])
    args = cli.parse_args()
    pilot(args.tag,args.method=='mixed')

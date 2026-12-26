"""Read the original task exits and the final model on the same old examples.

Only run() and its helpers require the GPU and unarchived inputs. The numeric
summary and its checks can run offline on a CPU, using only the main branch.
"""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from .metrics import digest, require, validate
from .report import HERE, label, save, table

ROOT = HERE/'records'/'256000'
N = 256000
METHODS = ('stream-loop','stream-tied','stream-sample','stream-replay','inflora')
PANELS = ('active','released','never','dev')


def split_sizes(j):
    require(1<=j<=9,'Expected one of nine old tasks')
    # When the task first leaves, it is last in the round-robin allocation.
    keep = 256//9+int(j<=256%9)
    ever = 256//j
    return keep,ever-keep,1600-ever,256


def groups(order):
    from . import memory
    rest = []
    for i,ids in enumerate(order[:9]):
        require(Counter(ids)==dict.fromkeys(range(1600),16),'Changed old sample exposures')
        keep = memory.selection(order,9)[i]
        ever = memory.selection(order,i+1)[i]
        cohort = keep,ever[len(keep):],sorted(set(range(1600))-set(ever))
        require(keep==ever[:len(keep)] and tuple(map(len,cohort))==split_sizes(i+1)[:3]
                and sorted(sum(cohort,[]))==list(range(1600)), 'Unexpected memory membership')
        rest.append(cohort)
    require(len(rest)==9,'Incomplete training data')
    return rest


def references(bank,rows,keep,stop,i,memo):
    import torch
    from .model import capture
    # Preserve original order, including the short final batch of the original cache.
    refs = capture(bank,rows[:stop])+capture(bank,rows[stop:])
    if memo is not None:
        require(all(torch.equal(a,b) for j,ref in zip(keep,refs[:len(keep)],strict=True)
                    for a,b in zip(memo[i,j],ref,strict=True)), 'Different cached teacher')
    return refs


def matched(bank,rows,refs,stop):
    """Repeat capture's exact row order, batch size, padding and two tail batches."""
    import torch
    from .memory import residual
    require(len(rows)==len(refs) and 0<stop<len(rows),'Different panel lengths')
    risks=[]
    for start,end in ((0,stop),(stop,len(rows))):
        for a in range(start,end,12):
            sl=slice(a,min(a+12,end))
            ids,q=zip(*refs[sl])
            sizes=[len(r.target_ids) for r in rows[sl]]
            require(sizes==[len(v) for v in ids],'Different target lengths')
            z,target=bank.logits(bank.pack(rows[sl]))
            require(target.tolist()==[v for row in rows[sl] for v in row.target_ids],'Changed target offsets')
            diff=residual(z,torch.cat(ids).to(z.device),torch.cat(q).to(z.device))
            risks.extend(float(v.mean()) for v in diff.double().square().sum(-1).cpu().split(sizes))
    return risks


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def run(method):
    import torch
    from experiments.inflora_scaling import engine, protocol
    from experiments.loop_correction.archive import save_gz
    from experiments.loop_correction.prefix import load_backend
    from . import coverage, evaluate, model, protection, train
    require(method in METHODS and os.environ.get('CUDA_VISIBLE_DEVICES') in ('0','1','2','3')
            and torch.cuda.device_count()==1,'Unexpected method or device')
    origin=ROOT/(method+'.json.gz')
    record=read(origin)
    validate([record])
    plan,order,schedule=train.curriculum(N)
    partition=groups(order)
    require(record['method']==method and record['schedule']==schedule
            and record['tasks']==[x['task'] for x in plan], 'Unexpected stream')
    arm=record['arm']
    memo=None
    if method!='inflora':
        work=train.get_work('stream',arm,N)
        proof=record['training']['completion']
        cfg=record['training']['configuration']
        require(cfg['sources']==train.fingerprints() and cfg['deps']==digest(engine.identity(train.TAG))
                and digest(cfg)==proof['signature'],'Changed training backend')
        tip=train.read_tip(work,proof['signature'])
        require(tip['g']==16000 and tip['completed']==10 and tip['records']==proof['records'],
                'Wrong end checkpoint')
        memo=train.restore_memory(tip['memory'])
        require(set(memo)=={(i,j) for i,(keep,_,_) in enumerate(partition) for j in keep},
                'Final cache differs')
    data=dict(method=method,source=sha(origin),cohorts=digest(partition),code=sha(__file__),
              reader=sha(coverage.__file__),verified=0 if memo is None else len(memo),rows=[],inputs=[])
    def load(bank,k):
        if method=='inflora':
            state,key=evaluate.control_stage('inflora',N,k)
        else:
            state,key=evaluate.candidate_stage(work,'stream',arm,N,k,schedule)
        c=protection.cell(record,k,0)
        require(key==c['model'],'Mismatched stage checkpoint')
        protection.install(bank,state,c)
    dev=protocol.inputs(train.TAG,'dev')
    with torch.no_grad(), load_backend(train.TAG) as backend:
        backend.model.eval()
        bank=model.Bank(backend)
        pool=engine.train_data(train.TAG,backend,count=9)
        batch=[]
        for i,(keep,released,never) in enumerate(partition):
            load(bank,i+1)
            c=protection.cell(record,i+1,i)
            panel=engine.encoded(backend.tokenizer,dev[i])
            require(len(panel)==256 and len(pool[i])==1600 and digest([r['id'] for r in dev[i]])==c['ids']
                    and digest([r.ids[:-len(r.target_ids)] for r in panel])==c['prompts'],'Changed development order')
            rows=[pool[i][j] for j in keep+released+never]+panel
            require(len({tuple(r.ids[:-len(r.target_ids)]) for r in rows})==1856,
                    'Repeated training or development prompt')
            data['inputs'].append(digest([(r.ids,r.target_ids) for r in rows]))
            refs=references(bank,rows,keep,len(keep)+len(released),i,memo)
            stop=len(keep)+len(released)
            batch.append((rows,refs,stop))
            # Independent sensitivity / token readouts retain the common 8-row
            # analysis batches. Distances use the original teacher batches.
            meta=coverage.measure(bank,rows,refs,entry=True)
            comparison=meta['risk']
            meta['risk']=matched(bank,rows,refs,stop)
            require(max(meta['risk'])<=1.e-12,'Nonzero distance on identical teacher batches')
            data['rows'].append(dict(exit=meta,alternate_self=comparison))
            print(method,'checked teacher',i+1,flush=True)
        load(bank,10)
        for i,(rows,refs,stop) in enumerate(batch):
            data['rows'][i]['end']=matched(bank,rows,refs,stop)
            data['rows'][i]['alternate_end']=coverage.measure(bank,rows,refs)
            print(method,'checked endpoint',i+1,flush=True)
    data['seal']=digest(data)
    detail(data,record)
    dest=train.root()/'diagnostic'/('memory-'+method+'.json.gz')
    save_gz(dest,data)
    save_gz(ROOT/dest.name,data)


def failures(risk, before, after):
    a,b,v=[np.asarray(col) for col in (before,after,risk)]
    require(a.shape==b.shape==v.shape==(len(a),) and np.isfinite(v).all()
            and np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all(), 'Incomplete answer pairing')
    solved=a==1
    lost=solved & (b==0)
    above=solved & (v>.01)
    return dict(solved=int(solved.sum()),lost=int(lost.sum()),above=int(above.sum()),
                lost_above=int((lost&above).sum()))


def detail(data,record):
    from .coverage_report import summary
    method=data['method']
    require(method in METHODS and method==record['method'] and len(data['rows'])==9
            and data['verified']==(0 if method=='inflora' else 256)
            and digest({k:v for k,v in data.items() if k!='seal'})==data['seal'], 'Changed stream readout')
    cells={(c['k'],c['position']):c['pass'] for c in record['cells']}
    stats=[]
    for j,row in enumerate(data['rows'],1):
        sizes=split_sizes(j)
        require(all(len(row[k])==1856 for k in ('end','alternate_self','alternate_end'))
                and all(len(a)==1856 for a in row['exit'].values()),
                'Missing old prompts')
        require(max(row['exit']['risk'])<=1.e-12,'Wrong teacher layout')
        for field in ('alternate_self','alternate_end'):
            v=np.asarray(row[field])
            require(np.isfinite(v).all() and v.min()>=0 and v.max()<8.00001,'Invalid alternative readout')
        pos=0
        for panel,size in zip(PANELS,sizes,strict=True):
            if not size:
                continue
            where=slice(pos,pos+size)
            post=row['end'][where]
            x={k:v[where] for k,v in row['exit'].items()}
            rec=dict(method=method,j=j,task=record['tasks'][j-1],panel=panel,
                     self_max=max(x['risk']),**summary(x,post))
            rec.update(other_self=float(np.mean(row['alternate_self'][where])),
                       other_max=max(row['alternate_self'][where]),
                       other_end=float(np.mean(row['alternate_end'][where])),
                       changed_group=int(np.sum((np.asarray(row['alternate_end'][where])>.01)
                                                !=(np.asarray(post)>.01))))
            if panel=='dev':
                rec.update(failures(post,cells[j,j],cells[10,j]))
            stats.append(rec)
            pos+=size
    return stats


def pool(rows,panel):
    group=[r for r in rows if r['panel']==panel]
    require([r['j'] for r in group]==list(range(1,9 if panel=='released' else 10)), 'Missing panel')
    return dict(n=sum(r['n'] for r in group),mean1=float(np.mean([r['mean1'] for r in group])),
                rate=100*float(np.mean([r['absolute']/r['n'] for r in group])),
                sensitivity=float(np.mean([r['sensitivity'] for r in group])))


def section(records,output):
    if not all((records/('memory-'+name+'.json.gz')).exists() for name in METHODS):
        return []
    archive=[]
    panels=[]
    seen=set()
    for name in METHODS:
        path=records/(name+'.json.gz')
        item=read(records/('memory-'+name+'.json.gz'))
        require(item['source']==sha(path) and name==item['method'] and item['code']==sha(__file__)
                and item['reader']==sha(HERE/'coverage.py') and len(item['inputs'])==9,
                'Changed source of stream data')
        rec=read(path)
        archive.append(rec)
        seen.add((item['cohorts'],tuple(item['inputs'])))
        panels.extend(detail(item,rec))
    validate(archive)
    require(len(seen)==1,'Different cache partitions')
    save(output/'stream-memory-tasks.csv',panels)
    merged,values,flips=[],[],[]
    for name in METHODS:
        rows=[r for r in panels if r['method']==name]
        by_panel={k:pool(rows,k) for k in PANELS}
        for k,v in by_panel.items():
            merged.append(dict(method=name,panel=k,**v))
        values.append([label(name),*[f"{a['mean1']:.5f}" for a in by_panel.values()],
                       *[f"{by_panel[k]['rate']:.2f}" for k in ('active','never','dev')]])
        solved,lost,high,high_lost=[sum(r[k] for r in rows if r['panel']=='dev')
                                   for k in ('solved','lost','above','lost_above')]
        flips.append([label(name),solved,lost,f'{high_lost} / {high}',
                      f'{lost-high_lost} / {solved-high}'])
    save(output/'stream-memory.csv',merged)
    def group_by_task(j):
        r=[a for a in panels if a['method']=='stream-loop' and a['j']==j]
        means={a['panel']:a['mean1'] for a in r}
        return [r[0]['task'],*[f'{means[k]:.5f}' if k in means else '—' for k in PANELS],
                r[-1]['lost'],r[-1]['solved']]
    return ['## 从各任务学完到第十项终点',
            '[等任务权重汇总](stream-memory.csv) · [各任务分组与读数](stream-memory-tasks.csv)',
            '以下使用完整任务流，各方法均在自己的第 1 至 9 阶段读出对应任务的分布，以第 10 阶段的模型对照。'
            '最终仍在缓存 256 题、曾入缓存后移出 466 题、从未入缓存 13,678 题，另有 2,304 道开发题。'
            '各项内题目等权，随后对任务等权。移出组只含前八项，其余组含九项。'
            'InfLoRA 没有这一缓存，按相同题号分组。每行使用自己的历史教师，不能按不同方法的风险直接推断生成分数。',
            table(['方法','保留 R','移出 R','未入 R','开发 R','保留高 %','未入高 %','开发高 %'],values),
            'R 为终点到刚学完时的预测距离，沿参考答案前缀计算。高指 R 大于 0.01，只作统一分组。'
            '以每项刚学完时 vLLM 答对的开发题为分母，在终点统计失答。',
            table(['方法','刚学完时答对','失答','高组失答 / 题数','其余失答 / 题数'],flips),
            '### LGR 按旧任务分解',
            table(['旧任务','保留 R','移出 R','未入 R','开发 R','开发失答','原答对'],
                  [group_by_task(j) for j in range(1,10)]),
            '教师和评测都使用相同的 12 题分批、尾批、顺序和填充。'
            f"在刚学完时重复计算，最大自距离为 {max(r['self_max'] for r in panels):.3g}。"
            '对四个使用缓存的组，均逐位复核了最后 256 题所保存的类别和教师张量。',
            '### 批次布局复核',
            '下表仅用九项开发题，教师固定为原批次。另以 8 题一批重读相同模型，'
            '统计自距离、终点距离和按 0.01 分组时改变分组的题数。逐任务文件中的 logits 敏感度和参考答案命中使用 8 题布局。',
            table(['方法','自距离均值 8','自距离最大 8','终点 R 原布局','终点 R 8','改变分组 / 2,304'],
                  [layout_row(name,panels) for name in METHODS])]


def layout_row(name,panels):
    rows=[r for r in panels if r['method']==name and r['panel']=='dev']
    return [label(name),f"{np.mean([r['other_self'] for r in rows]):.6f}",
            f"{max(r['other_max'] for r in rows):.6f}",f"{np.mean([r['mean1'] for r in rows]):.5f}",
            f"{np.mean([r['other_end'] for r in rows]):.5f}",sum(r['changed_group'] for r in rows)]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=METHODS)
    run(**vars(parser.parse_args()))

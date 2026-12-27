"""Post-hoc one-token intervention on the four primary trajectories only."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import time
from types import SimpleNamespace

from experiments.lgr.metrics import digest, require
from experiments.lgr.report import save, table, text
from .report import HERE, check_panels, label, read

ARMS=('lora-adam','lora-loop','inflora-adam','inflora-loop')
OPEN,FILL=2790,7533
STAGES=range(7,11)


def prefixed(heads,outputs,cap):
    rows=[]
    for head,output in zip(heads,outputs,strict=True):
        require(head in (OPEN,FILL) and 0<len(output.token_ids)<cap,'Wrong prefix or completion budget')
        rows.append(SimpleNamespace(token_ids=[head,*output.token_ids],finish_reason=output.finish_reason))
    return rows


def summarize(original,item):
    r,s=item['replay'],item['intervention']
    first=item['first']
    d,e=item['replay_diff'],item['intervention_diff']
    require(len(first)>0 and set(first)<={OPEN,FILL} and (FILL in first or not any(e)),
            'Unexpected opening token or failed reuse')
    all_masks=[c[key] for c in (original,r,s) for key in ('pass','valid')]+[d,e]
    require(all(len(x)==len(first) and set(x)<={0,1} for x in all_masks),'Invalid trial masks')
    for j,head in enumerate(first):
        a,b,c=[(p['pass'][j],p['valid'][j]) for p in (original,r,s)]
        require(all(hit<=valid for hit,valid in (a,b,c)) and (d[j] or a==b)
                and (e[j] or (b==c and head==OPEN)), 'Unchanged output has inconsistent labels')
        require(head==OPEN or a==b==(0,0),'A bare fill action cannot start a JSON array')
    rows=[]
    for name,token in [('all',None),('changed',FILL),('same',OPEN)]:
        ix=[i for i,t in enumerate(first) if token is None or t==token]
        def count(p,key='pass'):
            return sum(p[key][i] for i in ix)
        def lost(left,right):
            return sum(left['pass'][i]>right['pass'][i] for i in ix)
        rows.append(dict(group=name,n=len(ix),batch_reused=FILL not in first,
             original_correct=count(original),original_valid=count(original,'valid'),
             replay_changed=sum(d[i] for i in ix),replay_correct=count(r),replay_valid=count(r,'valid'),
             replay_lost=lost(original,r),replay_won=lost(r,original),
             intervention_changed=sum(e[i] for i in ix),intervention_correct=count(s),
             intervention_valid=count(s,'valid'),won=lost(s,r),lost=lost(r,s)))
    return rows


def primary_cell(body,k):
    c,=[x for x in body['cells'] if x['k']==k and x['task']=='jugs']
    require(c['position']==7 and c['cap']==192 and c['model']==body['training']['stages'][k-1]['weights'],
            'Wrong jugs panel or model')
    return c


def collect(root,body,k,refs,plan,backend,worker,tok,driver):
    from experiments.ouro_crg_full_sft.common import lock
    from experiments.long_training_retention.measure import grade
    from . import evaluate as ev
    arm=body['arm']
    cell=primary_cell(body,k)
    code=ev.decoder_id(body['decoder'])
    key=ev.stage(root/arm,plan,k)['weights']
    cap=cell['cap']
    src=ev.source(arm,k,key,'jugs',7,cap,refs,code)
    original,items=ev.common.verify_file(root/'eval'/arm/f'stage-{k}',src,refs)
    ev.common.check_vllm(original,items,refs,tok)
    require(cell['rows_sha256']==original['rows_sha256'] and cell['model']==key
            and cell['projection_sha256']==original['projection_sha256'],'Primary result changed')
    heads=[r['token_ids'][0] for r in items]
    require(set(heads)<={OPEN,FILL} and all(len(r['token_ids'])>=2 for r in items),'Unexpected primary heads')
    prompts=[ev.common.prompt_ids(tok,row['prompt'],2048-cap) for row in refs]
    out=root/'jug-prefix'/arm/f'stage-{k}'
    model=None
    if backend is not None:
        model=ev.torch.load(root/arm/f'stage-{k}.pt',map_location='cpu',weights_only=True)
    install=ev.common.installed(backend,worker,model,'inflora',4) if model is not None else nullcontext()
    trial=dict(arm=arm,stage=k,first=heads,source=digest(cell),driver=driver)
    rows=[items]
    with lock(out/'decode.lock'),install as folded:
        require(folded is None or folded==cell['projection_sha256'],'Different model installed')
        for mode,initial in [('replay',heads),('intervention',[OPEN]*len(heads))]:
            if mode=='intervention' and heads==initial:
                trial[mode]=trial['replay']
                rows.append(rows[-1])
                continue
            folder=out/mode
            feed=[p+[t] for p,t in zip(prompts,initial,strict=True)]
            source=dict(src,kind='conditional_first_token',mode=mode,primary=cell['rows_sha256'],
                        prefix=digest(initial),input_ids=digest(feed),continuation=cap-1,driver=driver)
            if backend is not None and not (folder/'jugs.json').exists():
                from looplora.vllm_backend import VLLMBackend
                start=time.monotonic()
                result=VLLMBackend._completions(backend,feed,cap-1)
                samples=ev.common.complete(refs,prefixed(initial,result,cap),tok)
                extra=dict(caps=cap,prompts=digest(prompts),calls=worker.check(),elapsed=time.monotonic()-start,
                           hardware=ev.torch.cuda.get_device_name(),projection_sha256=folded,torch=str(ev.torch.__version__))
                ev.common.store_file(folder,source,refs,samples,extra)
            header,new=ev.common.verify_file(folder,source,refs)
            ev.common.check_vllm(header,new,refs,tok)
            require(header['projection_sha256']==cell['projection_sha256'] and header['hardware']==cell['hardware']
                    and header['torch']==body['decoder']['torch'] and header['prompts']==cell['prompts']
                    and [r['token_ids'][0] for r in new]==initial,'Different continuation setup')
            scored=grade('jugs',refs,new,header['score'])
            trial[mode]={'pass':[int(r['value']/100) for r in scored],'valid':[r['valid'] for r in scored],
                         'length':[r['length'] for r in scored],'sha256':header['sha256'],
                         'rows':header['rows_sha256'],'request':digest(source)}
            rows.append(new)
    for name,left,right in zip(('replay_diff','intervention_diff'),rows[:-1],rows[1:],strict=True):
        trial[name]=[int(a['token_ids']!=b['token_ids']) for a,b in zip(left,right,strict=True)]
    counts=summarize(cell,trial)
    print(arm,k,counts[0],flush=True)
    return trial


def decode(ingest=False):
    from experiments.inflora_scaling import evaluate as ev,protocol
    from . import evaluate as e
    root=Path(os.environ['LOOP_ADAM_ROOT'])
    plan=protocol.plan(e.TAG,e.N)
    dev=ev.inputs(e.TAG,'dev')[6]
    require(ev.settings(e.TAG)[2][6]=='jugs' and len(dev)==256 and ev.EVAL_TOKENS['jugs']==192,
            'Unmatched jugs dataset')
    bodies=[read(HERE/'records'/(arm+'.json.gz')) for arm in ARMS]
    check_panels(bodies)
    if ingest:
        from transformers import AutoTokenizer
        from experiments.loop_correction.archive import save_gz
        from .audit import _decoder
        spec=_decoder(root/'eval',e.decoder_id(bodies[0]['decoder']),ev)
        tok=AutoTokenizer.from_pretrained(os.environ['LOOPLORA_OURO_SNAPSHOT'],trust_remote_code=True,local_files_only=True)
        ctx=nullcontext((None,None))
    else:
        require(os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1','2','3') and e.torch.cuda.device_count()==1
                and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID','Expected one local GPU')
        spec=e.decoder(ev)
        ctx=e.common.engines(e.TAG,'vllm',ev)
    require(e.decoder_id(spec)==e.decoder_id(bodies[0]['decoder']),'Decoder changed')
    driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    trials=[]
    with ctx as (backend,worker):
        if not ingest:
            tok=backend.tokenizer
        require(tok.decode([OPEN])=='["' and tok.decode([FILL])=='fill','Unexpected tokenizer')
        for body in bodies:
            for k in STAGES:
                trials.append(collect(root,body,k,dev,plan,backend,worker,tok,driver))
    if ingest:
        save_gz(HERE/'records'/'jug-prefix.json.gz',trials)


def report(records=HERE/'records',out=HERE/'report'):
    trials=read(records/'jug-prefix.json.gz')
    driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    require([(r['arm'],r['stage']) for r in trials]==[(h,k) for h in ARMS for k in STAGES],
            'Incomplete opening trials')
    rows=[]
    for tr in trials:
        arm,k=tr['arm'],tr['stage']
        cell=primary_cell(read(records/(arm+'.json.gz')),k)
        require(tr['driver']==driver and tr['source']==digest(cell)
                and (FILL in tr['first'] or tr['intervention']==tr['replay']),'Unmatched opening receipt')
        rows.extend(dict(arm=arm,k=k,**r) for r in summarize(cell,tr))
    require(sum(r['n'] for r in rows if r['group']=='changed')==513,'Unexpected opening distribution')
    mixed=[r for r in rows if r['group']=='same' and not r['batch_reused'] and r['n']]
    frequency=Counter(q.count(FILL) for q in zip(*(tr['first'] for tr in trials),strict=True))
    require(frequency=={1:6,2:243,3:7},'Unexpected repeat counts')
    require([r['n'] for r in mixed]==[249,6] and sum(r['batch_reused'] for r in rows if r['group']=='all')==13
            and [(r['arm'],r['k'],r['n']) for r in rows if r['group']=='changed' and r['n']]==
            [('lora-loop',8,7),('lora-loop',9,250),('lora-loop',10,256)],'Unexpected mixed batch')
    out.mkdir(exist_ok=True,parents=True)
    save(out/'jug-prefix.csv',rows)
    text(out/'jug-prefix.md',['# 倒水题只给首个标点后，能否继续生成正确动作',
         '[原成绩](README.md) · [事后重排分隔符](errors.md) · [方法](../README.md#固定倒水题首个输出-token-的事后实验) · [明细](jug-prefix.csv) · [匿名逐题记录](../records/jug-prefix.json.gz)',
         '这是另行设计的条件生成诊断。使用四条主训练流，第 7 到 10 阶段各 256 道倒水题。原组直接生成。重放组用该检查点该题原先生成的首 token 作为预填充的最后一个 token。指定组给定 JSON 字符串数组的起始标点 `["`，不提供动作。两组续写均使用 vLLM 贪心解码，总上限含首 token 都为 192。严格按原始格式与最终状态计分。主表保持原始成绩。',
         '重放序列变化是重放与原组生成 token 不同的题数。后两列是指定组相对重放组的变化。若整批首 token 均相同，则共用同一次生成。',
         table(['更新','阶段','原答对','重放序列变化','重放有效','重放答对','指定有效','指定答对','新答对','失答'],
             [[label(r['arm']),r['k'],*(r[f] for f in ('original_correct','replay_changed','replay_valid','replay_correct',
                 'intervention_valid','intervention_correct','won','lost'))] for r in rows if r['group']=='all']),
         '## 首 token 实际发生替换的子集',
         '原生成以 fill 开头的 513 题次覆盖全部 256 道题，6 道出现一次，243 道出现两次，7 道出现三次。按原输出选择的这个子集和对应重放均以 fill 开头，必然不符合 JSON 格式。因此新增答对数等于指定组的答对数，不能单独用于度量动作质量的提升。指定首 token 可能改变后续动作。条件生成无法用来估计无提示的模型成绩。',
         table(['更新','阶段','题次','重放有效','重放答对','指定有效','指定答对','新答对','失答'],
             [[label(r['arm']),r['k'],*(r[f] for f in ('n','replay_valid','replay_correct','intervention_valid',
                 'intervention_correct','won','lost'))] for r in rows if r['group']=='changed' and r['n']]),
         '## 混合批次中首 token 保持相同的题目',
         '第 8、9 阶段的 255 题次自身的输入前缀保持相同，批内其他输入有变化。两次续写在相同模型上独立执行。序列变化统计两份续写 token 不同的题次。vLLM 没有启用批次不变模式，其他输入改变后仍可能有调度和数值差异。其余 13 个整批复用同一次生成，不能用于评估重复解码的一致性。',
         table(['更新','阶段','题次','序列变化','重放有效','重放答对','指定有效','指定答对','新答对','失答'],
             [[label(r['arm']),r['k'],*(r[f] for f in ('n','intervention_changed','replay_valid','replay_correct',
                 'intervention_valid','intervention_correct','won','lost'))] for r in mixed])])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    opts=parser.add_mutually_exclusive_group()
    opts.add_argument('--generate',action='store_true')
    opts.add_argument('--ingest',action='store_true')
    args=parser.parse_args()
    if args.generate or args.ingest:
        decode(args.ingest)
    if not args.generate:
        report()

"""Post-hoc outcome diagnostics. No changes to generation or the primary grader."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import re

from experiments.lgr.metrics import digest, require
from experiments.lgr.report import save, table, text
from .report import HERE, check_panels, label, read, select_arms, selection_options


# The entire prediction must be made of original moves and separators. No
# approximate matching, inferred pours, changing labels or trimming explanations.
MOVE=r'(?:(?:fill|empty) [ABC]|pour [ABC]->[ABC])'
BARE=re.compile(MOVE+r'(?:[ \t]*(?:,|\r?\n)[ \t]*'+MOVE+r')*')
ITEM='(?:'+MOVE+'|"'+MOVE+'")'
SEPARATORS=r'[ ,;\n\r\t]+'
FREE=re.compile(ITEM+'(?:'+SEPARATORS+ITEM+r')*[ ,;\r\n\t]*')


def serialize_actions(prediction):
    s=prediction.strip(' \t\r\n')
    if not FREE.fullmatch(s):
        return 3,None
    actions=re.findall(MOVE,s)
    if any(a.startswith('pour') and a[5]==a[-1] for a in actions):
        return 3,None
    return (1 if BARE.fullmatch(s) else 2),actions


def classify_plan(prediction,ref,valid,correct):
    from experiments.long_training_retention.jug_actions import first_failure
    from looplora.crg_scoring import score_crg_example
    require(score_crg_example('jugs',prediction,ref)==(valid,correct),'Mismatched original plan')
    if valid:
        kind,moves=0,json.loads(prediction)
    else:
        kind,moves=serialize_actions(prediction)
        if moves is None:
            return kind,-2
    ok,final=score_crg_example('jugs',json.dumps(moves),ref)
    pos=first_failure(ref['metadata']['puzzle'],moves)
    require(ok and final==(pos==-1) and (not valid or correct==final),'Disagreement on executed moves')
    return kind,pos


def jug_stats(c,flags):
    counts=Counter()
    for (kind,pos),valid,passed in zip(flags,c['valid'],c['pass'],strict=True):
        require(kind in range(4) and type(pos) is int and pos>=-2 and (pos==-2)==(kind==3)
                and valid==(kind==0) and passed==(valid and pos==-1),'Invalid action status')
        counts[kind]+=1
        counts['solved']+=pos==-1
        counts['tight']+=kind<2 and pos==-1
        counts['short']+=pos==0
        counts['bad']+=pos>0
    n=len(flags)
    require(counts['solved']+counts['short']+counts['bad']+counts[3]==n,'Missing plan')
    return dict(valid=counts[0],original=sum(c['pass']),length=sum(c['length']),
                narrow_wrapped=counts[1],extended_only=counts[2],readable=n-counts[3],
                narrow_correct=counts['tight'],extended_correct=counts['solved'],
                too_short=counts['short'],wrong_moves=counts['bad'],unparsed=counts[3])


def ten_stats(c,pred,target):
    wrong=0
    for bit,ten,ok,hit in zip(pred,target,c['valid'],c['pass'],strict=True):
        require(bit in (0,1) and ten in (0,1) and (not bit or (ok and ten==hit)),
                'Invalid response category')
        wrong+=bit and not hit
    return dict(correct=sum(c['pass']),valid=sum(c['valid']),length=sum(c['length']),
                target_ten=sum(target),ten=sum(pred),wrong_ten=wrong,
                other_errors=len(pred)-sum(c['pass'])-wrong)


def matrix_stats(c):
    same,right,wrong=0,0,0
    for q,a,valid,passed in zip(c['identity_target'],c['identity_output'],c['valid'],c['pass'],strict=True):
        require(q in (0,1) and a in (0,1) and (not a or valid) and passed*q<=a and passed*a==a*q,
                'Inconsistent matrix identity flags')
        same+=q
        right+=q*passed
        wrong+=(1-q)*a
    return dict(correct=sum(c['pass']),valid=sum(c['valid']),copy_target=same,copy_solved=right,
                changed_target=len(c['pass'])-same,changed_solved=sum(c['pass'])-right,wrong_copy=wrong)


def matrix_pairs(candidate,native):
    require(candidate['k']==native['k']==10 and
            all(candidate[k]==native[k] for k in ('ids','task','identity_target')),
            'Different endpoint question sets')
    x,y=matrix_stats(candidate),matrix_stats(native)
    joint=left=right=native_copy=candidate_copy=0
    native_invalid=native_capped=candidate_invalid=candidate_capped=uncapped_won=uncapped_lost=0
    for i,same in enumerate(candidate['identity_target']):
        if same:
            continue
        a,b=candidate['pass'][i],native['pass'][i]
        ac,bc=candidate['identity_output'][i],native['identity_output'][i]
        joint+=a*b
        left+=a*(1-b)
        right+=(1-a)*b
        native_copy+=a*bc
        candidate_copy+=b*ac
        clean=all(v['valid'][i] and not v['length'][i] for v in (candidate,native))
        if a and not b:
            native_invalid+=1-native['valid'][i]
            native_capped+=native['length'][i]
            uncapped_won+=int(clean)
        if b and not a:
            candidate_invalid+=1-candidate['valid'][i]
            candidate_capped+=candidate['length'][i]
            uncapped_lost+=int(clean)
    require(left+joint==x['changed_solved'] and right+joint==y['changed_solved'],
            'Paired counts do not agree')
    return dict(eligible=x['changed_target'],joint=joint,only_candidate=left,only_native=right,
                native_copy=native_copy,candidate_copy=candidate_copy,net=left-right,
                native_invalid=native_invalid,native_capped=native_capped,
                candidate_invalid=candidate_invalid,candidate_capped=candidate_capped,
                both_valid_uncapped_won=uncapped_won,both_valid_uncapped_lost=uncapped_lost,
                identity_net=x['copy_solved']-y['copy_solved'])


def selected(body):
    return {(c['task'],c['k']):c for c in body['cells'] if c['position']<=c['k']}


def collect(body,root,dev):
    from experiments.long_training_retention.measure import grade,unpack
    masks={}
    for (task,k),c in selected(body).items():
        if task not in ('jugs','binary_alternation'):
            continue
        refs=dev[c['position']-1]
        raw=root/'eval'/body['arm']/f'stage-{k}'/(task+'.jsonl.gz')
        items=unpack(dict(c,rows=256),raw.read_bytes())
        scored=grade(task,refs,items,c['score'])
        require(c['pass']==[r['value']/100 for r in scored] and c['valid']==[r['valid'] for r in scored],
                'Raw answer mismatch')
        if task=='jugs':
            flags=[classify_plan(item['prediction'],ref,valid,hit)
                   for item,ref,valid,hit in zip(items,refs,c['valid'],c['pass'],strict=True)]
        else:
            flags=[int(item['prediction'].strip(' \t\r\n')=='10') for item in items]
        masks[task+str(k)]=flags
    ref10=[int(q['target']=='10') for q in dev[1]]
    return dict(arm=body['arm'],source=digest(body),masks=masks,ref10=ref10)


def run(primary=False,ingest=False,records=HERE/'records',out=HERE/'report',controls=None):
    bodies=[read(records/(arm+'.json.gz')) for arm in select_arms(primary,controls)]
    check_panels(bodies)
    order=bodies[0]['tasks']
    require([order[i] for i in (1,2,6,7)]==['binary_alternation','binary_matrix','jugs','rotate_matrix'],
            'Unexpected diagnostic task order')
    if ingest:
        from experiments.inflora_scaling import protocol
        dev=protocol.inputs('ouro-crg','dev')
    jugs,integers,matrices=[],[],[]
    anchors={}
    for body in bodies:
        arm=body['arm']
        path=records/f'errors-{arm}.json.gz'
        if ingest:
            from experiments.loop_correction.archive import save_gz
            extra=collect(body,Path(os.environ['LOOP_ADAM_ROOT']),dev)
        else:
            extra=read(path)
        require(extra['arm']==arm and extra['source']==digest(body)
                and len(extra['masks'])==13 and anchors.setdefault('ten',extra['ref10'])==extra['ref10'],
                'Different task records')
        for (task,k),c in sorted(selected(body).items()):
            ids=dict(arm=arm,task=task,stage=k)
            if task=='jugs':
                jugs.append(dict(ids,**jug_stats(c,extra['masks'][task+str(k)])))
            elif task=='binary_alternation':
                integers.append(dict(ids,**ten_stats(c,extra['masks'][task+str(k)],extra['ref10'])))
            elif task in ('binary_matrix','rotate_matrix'):
                require(anchors.setdefault(task,c['identity_target'])==c['identity_target'],
                        'Different identity targets')
                matrices.append(dict(ids,**matrix_stats(c)))
        if ingest:
            save_gz(path,extra)
    require((len(jugs),len(integers),len(matrices))==tuple(len(bodies)*m for m in (4,9,11)),
            'Incomplete task coverage')
    require(sum(anchors['ten'])==1,'Unexpected reference panel')
    panels={b['arm']:selected(b) for b in bodies}
    pairs=[dict(arm=a,task=t,**matrix_pairs(data[t,10],panels[a.split('-')[0]+'-adam'][t,10]))
           for a,data in panels.items() if not a.endswith('-adam') for t in ('binary_matrix','rotate_matrix')]
    out.mkdir(exist_ok=True,parents=True)
    save(out/'errors-matrix-pairs.csv',pairs)
    for name,rows in [('jugs',jugs),('binary',integers),('matrices',matrices)]:
        save(out/('errors-'+name+'.csv'),rows)
    text(out/'errors.md',['# 倒水题、二进制交替题和矩阵题的输出变化',
         '[汇总](README.md) · [阶段分差](path.md) · [评分器](../../../looplora/crg_scoring.py) · [诊断代码](../errors.py)',
         '事后检查。查看两对主结果后选择这四项，逐题计数，每格分母均为 256。下述诊断不改动任何训练、模型输出或主表分数。',
         '## 倒水题　动作能否执行并达到目标',
         '原评分要求合法 JSON 数组，且动作执行后的终态有一个水壶达到目标。对格式错误的输出，窄规则仅接受由逗号或换行分隔的完整动作。宽规则另允许分号、空白、末尾分隔符和成对的双引号。两种规则都要求全文匹配，只加 JSON 封装，不改动动作、顺序和水壶标签。对可解析序列使用原评分器执行，再用状态空间搜索独立核对结果。',
         '窄、宽两列都累计原来答对的题。末四列宽规则答对、动作数少于最短解、长度足够但动作未解出、不可解析合计为 256。不可解析的输出未推断动作。[全部阶段计数](errors-jugs.csv)',
         table(['更新','阶段','原格式有效','原答对','窄规则答对','宽规则答对','过短','动作错误','不可解析'],
              [[label(r['arm']),r['stage'],*(r[k] for k in ('valid','original','narrow_correct',
               'extended_correct','too_short','wrong_moves','unparsed'))] for r in jugs]),
         '## 二进制交替题　输出 10 的频率',
         '开发集只有 1 题的正确答案是 10。这里统计去除首尾空白后恰为 10 的输出，保留所有其他错误。该数值在查看生成分布后选定。表中列出刚学完与终点。[第 2 至 10 阶段](errors-binary.csv)',
         table(['更新','阶段','答对','格式有效','输出 10','其中错误','其他错误'],
              [[label(r['arm']),r['stage'],*(r[k] for k in ('correct','valid','ten','wrong_ten','other_errors'))]
               for r in integers if r['stage'] in (2,10)]),
         '## 矩阵题　输入原样返回能否得分',
         '以原评分器核查把输入矩阵原样返回是否得分。按解析后的矩阵比较，允许等价的序列化格式。最后一列只计必须改动矩阵、模型却返回了原矩阵的错误。输出恰好与输入一致不能确定生成过程。[逐阶段计数](errors-matrices.csv)',
         table(['更新','任务','阶段','答对','原样即可得分','其中答对','必须改动','其中答对','错误原样返回'],
              [[label(r['arm']),r['task'],r['stage'],*(r[k] for k in ('correct','copy_target','copy_solved',
                'changed_target','changed_solved','wrong_copy'))] for r in matrices
                if r['stage'] in (order.index(r['task'])+1,10)],2),
         '## 必须改变矩阵的题目中，哪些题在终点答对',
         '查看历史正则的结果后增加同题配对。每一行与同宿主 Adam 比较。两列原样返回均为前一列的子集，分别计 Adam 和该组答错时原样返回输入的次数。末列另计原样返回即可得分的题目，两个分差相加得到该任务总分差，单位均为题。[计数 CSV](errors-matrix-pairs.csv)另列只有一方答对的题目中，双方都格式有效且均未达长度上限的题数。格式无效和达到长度上限可能重叠。',
         table(['更新','任务','必须改动','共同答对','仅该组对','其中 Adam 原样返回','仅 Adam 对','其中该组原样返回','改动题净差','其余题净差'],
              [[label(r['arm']),r['task'],*(r[k] for k in ('eligible','joint','only_candidate','native_copy',
                'only_native','candidate_copy','net','identity_net'))] for r in pairs],2)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    selection_options(p)
    p.add_argument('--ingest',action='store_true')
    run(**vars(p.parse_args()))

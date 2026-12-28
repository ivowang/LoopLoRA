"""Post-hoc CRG error counts for the two tasks with the largest immediate-to-final drop."""
import argparse
import gzip
import json
import os
from pathlib import Path

from experiments.long_training_retention.catalog import digest,require,sha
from looplora.crg_scoring import _parse_matrix, _WHITESPACE, score_crg_example
from . import ledger as l, scores as s, report as r

MATRIX='binary_matrix'
ALT='binary_alternation'
DEV={MATRIX:'61905f093d4e7c62c2a87f3b84e57fe12a43435f762bc25efc38fe421168f52f',
     ALT:'b65a06e7d9c02e5aecc8c92acca7eeef2f1f4030750aca040e52798d311a605a'}
DEST=l.ROOT/'crg/errors'


def measure(task,row,raw):
    require(task in DEV and score_crg_example(task,row['target'],row)==(True,True),'Incorrect reference')
    valid,correct=score_crg_example(task,raw,row)
    result=dict(valid=int(valid),correct=int(correct))
    text=raw.strip(_WHITESPACE) if valid else None
    if task==MATRIX:
        inp=row['metadata']['matrix']
        matrix=_parse_matrix(row['target'].strip(_WHITESPACE),len(inp))
        pred=_parse_matrix(text,len(inp)) if valid else None
        flat=lambda mat:[x for line in mat for x in line]
        truth=flat(matrix)
        pairs=list(zip(truth,flat(pred),strict=True)) if valid else []
        return dict(result,cells=len(truth),far=sum(x>=2 for x in truth),wrong=sum(x!=y for x,y in pairs),
                    to_one=sum(x>=2 and y==1 for x,y in pairs),copy_error=int(pred==inp and not correct))
    truth=int(row['target'])
    number=int(text) if text and len(text)<128 else None
    return dict(result,impossible=int(truth==-1),neg_ok=int(truth==-1 and correct),
                near=int(truth>=0 and number is not None and number>=0 and abs(truth-number)==1))


def stats(arm,c,items):
    task=c['task']
    require(len(items)==len(c['values']) and task in DEV,'Wrong number of examples')
    for x,v,f in zip(items,c['values'],c['valid'],strict=True):
        require(all(type(y) is int and y>=0 for y in x.values()) and 100*x['correct']==v
                and x['valid']==f and 0<=x['correct']<=f<=1,'Error vector changed')
        if task==MATRIX:
            require(set(x)=={'correct','valid','cells','far','wrong','to_one','copy_error'}
                    and 0<x['cells'] and x['to_one']<=x['far']<=x['cells']
                    and x['to_one']<=x['wrong']<=f*x['cells'] and x['copy_error']<=f-x['correct']
                    and v==100*int(f and not x['wrong']), 'Inconsistent cell counts')
        else:
            require(set(x)=={'correct','valid','impossible','neg_ok','near'} and x['impossible']<=1
                    and x['neg_ok']==x['correct']*x['impossible']
                    and x['near']<=min(1-x['impossible'],f-x['correct']), 'Inconsistent count errors')
    sums={k:sum(x[k] for x in items) for k in items[0]}
    if task==MATRIX:
        sums.update(valid_cells=sum(x['cells']*x['valid'] for x in items),
                    one_bad=sum(x['wrong']==1 for x in items))
    return dict(arm=arm,stage=c['k'],task=task,rows=len(items),capped=sum(c['length']),**sums)


def selected(d):
    return [v for v in d['cells'] if v['task'] in DEV and v['position']<=v['k']]


def source(arm,base):
    if arm not in s.FROZEN:
        return Path(os.environ.get('DEPTH_REUSE_ROOT',base/'depth-reuse-ouro-101'))/'ouro-crg/256000'/arm/'eval'
    rel=s.FROZEN[arm][0]
    name=rel.split('/')[-1]
    return (base/'loop-adam-ouro-crg-101/eval'/name if rel.startswith('loop_adam/') else
            base/'lgr-ouro-crg-101/eval/vllm'/name/'ouro-crg/256000')


def build(arm,d,base):
    inputs=Path(os.environ.get('REP_DATA',base/'long-training-retention-seed101/inputs'))/'crg'
    rows=[]
    for c in selected(d):
        task=c['task']
        dev=inputs/task/'dev.jsonl'
        path=source(arm,base)/f"stage-{c['k']}"/(task+'.jsonl.gz')
        require(sha(dev)==DEV[task] and sha(path)==c['sha256'],'Changed input or prediction')
        questions=[json.loads(x) for x in dev.read_bytes().splitlines()]
        data=[json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]
        ids=[x['id'] for x in questions]
        require(digest(ids)==c['ids'] and ids==[x['id'] for x in data] and digest(data)==c['rows_sha256']
                and digest([x['prediction'] for x in data])==c['texts'], 'Mismatched order or texts')
        outcomes=[measure(task,q,p['prediction']) for q,p in zip(questions,data,strict=True)]
        # The published supplement contains aggregated counts only.
        rows.append(dict(counts=stats(arm,c,outcomes),raw_file=c['sha256'],vectors=digest(outcomes)))
    return dict(data=rows,arm=arm,dev=DEV,scorer=sha(l.REPO/'looplora/crg_scoring.py'))


def verify(arm,d,payload):
    require(payload['arm']==arm and payload['dev']==DEV and payload['scorer']==sha(l.REPO/'looplora/crg_scoring.py'),
            'Wrong arm, development panel or scoring version')
    result=[]
    for c,row in zip(selected(d),payload['data'],strict=True):
        x=row['counts']
        require(row['raw_file']==c['sha256'] and len(row['vectors'])==64 and x['arm']==arm
                and x['task']==c['task'] and x['stage']==c['k'] and x['rows']==len(c['values'])==256
                and x['capped']==sum(c['length']) and x['valid']==sum(c['valid'])
                and 100*x['correct']==sum(c['values']),'Unmatched primary score')
        if x['task']==MATRIX:
            require(x['cells']==5906 and 0<=x['to_one']<=x['wrong']<=x['valid_cells']<=x['cells']
                    and x['to_one']<=x['far'] and 0<=x['one_bad']<=x['valid']-x['correct']
                    and 0<=x['copy_error']<=x['valid']-x['correct'],'Unmatched matrix tally')
        else:
            require(0<=x['neg_ok']<=x['impossible']==21 and 0<=x['near']<=x['valid']-x['correct'],
                    'Unmatched alternation tally')
        result.append(x)
    return result


def render(arms,check=False,archive=False):
    base=Path(os.environ.get('LOOPLORA_DATA','/data0/ziyi/looplora'))
    complete={}
    for arm,d in arms.items():
        path=DEST/(arm+'.json.gz')
        if archive:
            fresh=build(arm,d,base)
            verify(arm,d,fresh)
            l.store(path,fresh)
        complete[arm]=verify(arm,d,l.load(path))
    entries=[x for group in complete.values() for x in group]
    matrices=[x for x in entries if x['task']==MATRIX]
    alt=[x for x in entries if x['task']==ALT]
    table=[]
    for name,rows in complete.items():
        if name=='current-off':
            continue
        for x in rows:
            if x['task']==MATRIX and x['stage'] in (7,8,10):
                table.append([s.NAMES[name],x['stage'],x['correct'],x['valid'],x['capped'],x['one_bad'],
                              x['copy_error'],x['wrong'],x['valid_cells'],x['to_one']])
    parts=['# CRG · 两个二值输入任务的错误类型',
           '[全表](matrices.md) · [各阶段和任务的汇总](cells.csv) · [错误计数归档](../../records/crg/errors/)',
           '该分析在检查逐轮复用模型的全部十个阶段后提出。选取即时至终点净降最大的两项，'
           '并按同样的题目和口径核对所有已完成的对照。此处的“格”是题目中的矩阵元素。'
           '原评分要求完整答案正确，单格统计只用于定位变化。每项 256 题，题目和生成文本均不入库。',
           '## binary_matrix',
           '任务要求逐格给出到最近零值的曼哈顿距离。阶段 7 为学习 rotate_matrix 前，阶段 8 为刚学完该项。'
           '“一格错”和“误抄”均为题数，后者指错误输出与输入矩阵完全相同。两者可能重叠。'
           '错格及总格只计尺寸和格式合法的输出。最后一列计正确距离至少为 2、实际预测为 1 的格数。'
           '格式合法和生成触及长度上限分别统计。[各阶段 CSV](binary-matrix.csv)',
           r.table(['方法','阶段','对题','合法','触限','一格错','误抄','错格','总格','≥2 写成 1'],table)]
    table=[]
    for name,rows in complete.items():
        if name=='current-off':
            continue
        for x in rows:
            if x['task']==ALT and x['stage'] in (2,7,8,10):
                table.append([s.NAMES[name],x['stage'],x['correct'],x['valid'],x['capped'],x['neg_ok'],x['near']])
    parts+=['## binary_alternation',
            '任务要求最少交换次数。无可行解时返回 −1。256 题中 21 题无解，余下 235 题有解。'
            '“相差 1”仅统计标准值和回答均为非负数、相差恰好 1 的题。[各阶段 CSV](binary-alternation.csv)',
            r.table(['方法','阶段','对题','合法','触限','无解答对 / 21','相差 1'],table)]
    if 'current-off' in complete:
        parts+=['## 只关闭第 8 项本次提交的额外分支',
                '本表在同一个第 8 项检查点开关当期分支，保留前七项的全部提交。'
                '所有任务和阶段的数字见两个 CSV，方法名为 current-off。',
                r.table(['配置','任务','正确题','格式合法','触限'],
                        [[s.NAMES[m],x['task'],x['correct'],x['valid'],x['capped']]
                         for m in ('ours','current-off') for x in complete[m] if x['stage']==8])]
    parts+=['## 核验范围',
            '原始生成文件按评分存档中的压缩文件、逐条内容和生成文本摘要核对。'
            '对照开发集题目编号、标准答案和正式计分器逐题复算，保存计数和逐题分类向量摘要。'
            '离线检查可复算表格并核对正确、合法、触限数量与归档的一致性。重算错格和误差类型需要保留的生成文件和开发题。']
    docs={'errors.md':r.combine(*parts),'binary-matrix.csv':r.to_csv(matrices),
          'binary-alternation.csv':r.to_csv(alt)}
    for name,content in docs.items():
        path=r.OUT/'crg'/name
        if check:
            require(path.read_bytes()==content.encode(),'Stale error analysis')
        else:
            path.write_text(content)
    return len(entries)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive',action='store_true')
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    print('Verified stage and task pairs',render(r.collect()['crg'],check=args.check,archive=args.archive))

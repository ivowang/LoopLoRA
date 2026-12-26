"""Describe lost CRG answers on the three tasks with most net LGR losses.

Only archive() reads generation files. Never store predictions or prompt IDs.
"""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from .metrics import digest, require, validate

HERE=Path(__file__).resolve().parent
ROOT=HERE/'records'/'256000'
TASKS={2:'binary_alternation',3:'binary_matrix',8:'rotate_matrix'}
METHODS=('stream-loop','stream-tied','stream-sample','stream-replay','inflora','fisher','serial')


def difference(j,first,last,valid,capped):
    from looplora.crg_scoring import _INTEGER, _WHITESPACE, _parse_matrix
    require(j in TASKS,'Task has no answer comparison')
    if capped:
        return 'capped'
    if not valid:
        return 'invalid'
    x,y=first.strip(_WHITESPACE),last.strip(_WHITESPACE)
    if j==2:
        require(_INTEGER.fullmatch(x) and _INTEGER.fullmatch(y),'Unparseable swap counts')
        u,v=int(x),int(y)
        require(u!=v,'Equivalent counts cannot be a loss')
        if -1 in (u,v):
            return 'from_no' if u==-1 else 'to_no'
        return 'one' if abs(u-v)==1 else 'more'
    size=len(json.loads(x)) if x.startswith('[') else len(x.splitlines())
    a,b=_parse_matrix(x,size),_parse_matrix(y,size)
    require(a is not None and b is not None and a!=b,'Expected two valid and different matrices')
    changes=sum(p!=q for r,s in zip(a,b,strict=True) for p,q in zip(r,s,strict=True))
    return 'one' if changes==1 else 'two' if changes==2 else 'more'


def losses(a,b):
    return [i for i,(old,new) in enumerate(zip(a['pass'],b['pass'],strict=True)) if old and not new]


def counts(j,a,b,items):
    missed=losses(a,b)
    allowed={'one','more','from_no','to_no'} if j==2 else {'one','two','more'}
    for i,item in zip(missed,items,strict=True):
        expected={'capped'} if b['length'][i] else allowed if b['valid'][i] else {'invalid'}
        require(item in expected,'Changed error type, order or stop reason')
    copied=None if j==2 else sum(b['identity_output'][i] for i in missed)
    values=Counter(items)
    return dict(lost=len(missed),copy=copied,**{k:values[k] for k in sorted(allowed|{'capped','invalid'})})


def archive(raw,records=ROOT):
    evidence={}
    for method in METHODS:
        base=raw/'eval'/'vllm'/method/'ouro-crg'/'256000'
        source=(records/(method+'.json.gz')).read_bytes()
        data=json.loads(gzip.decompress(source))
        validate([data])
        require(data['method']==method,'Unmatched model')
        def load(cell):
            path=base/f"stage-{cell['k']}"/(cell['task']+'.jsonl.gz')
            binary=path.read_bytes()
            rows=[json.loads(line) for line in gzip.decompress(binary).splitlines()]
            require(sha256(binary).hexdigest()==cell['sha256'] and digest(rows)==cell['rows_sha256']
                    and digest([r['id'] for r in rows])==cell['ids'] and len(rows)==256,'Changed generation')
            return [r['prediction'] for r in rows]
        cells={(c['k'],c['position']):c for c in data['cells']}
        item={'source':sha256(source).hexdigest()}
        for j,task in TASKS.items():
            a,b=cells[j,j],cells[10,j]
            require(a['task']==b['task']==task and a['ids']==b['ids'],'Changed task order')
            first,last=load(a),load(b)
            item[task]=[difference(j,first[i],last[i],b['valid'][i],b['length'][i]) for i in losses(a,b)]
            counts(j,a,b,item[task])
        evidence[method]=item
    doc=dict(evidence=evidence,digest=digest(evidence))
    (records/'errors.json').write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n')


def section(records,output,archives):
    from .report import label,save,table
    path=records/'errors.json'
    if not path.is_file():
        return []
    doc=json.loads(path.read_bytes())
    require(set(doc['evidence'])==set(METHODS) and doc['digest']==digest(doc['evidence']),
            'Changed answer classifications')
    rows=[]
    for method in METHODS:
        data=doc['evidence'][method]
        source=(records/(method+'.json.gz')).read_bytes()
        require(data['source']==sha256(source).hexdigest() and method in archives,'Different scores')
        cells={(c['k'],c['position']):c for c in archives[method]['cells']}
        if method=='stream-loop':
            net={j:sum(cells[j,j]['pass'])-sum(cells[10,j]['pass']) for j in range(1,10)}
            require(set(sorted(net,key=net.get,reverse=True)[:3])==set(TASKS),'Different largest losses')
        for j,task in TASKS.items():
            rows.append(dict(method=method,task=task,**counts(j,cells[j,j],cells[10,j],data[task])))
    save(output/'answer-errors.csv',rows)
    def display(task,fields):
        return [[label(r['method']),*[r[k] for k in fields]] for r in rows if r['task']==task]
    result=['## 三项旧任务的失答形式',
            '按 LGR 的即时答对数减去终点答对数，事后选取净减少最多的三项。'
            '只分析刚学完时答对、终点答错的题，沿用原始整题 pass@1。先单列长度停止，再分格式错误和内容差异。'
            '这些题的正确答案唯一，比较的是按评分器规则解析后的数值。[各组计数](answer-errors.csv)',
            '### binary_alternation',
            '−1 表示无解。两端均为非负整数时，统计预测交换次数的绝对差。',
            table(['方法','失答','长度停止','格式错误','变为无解','无解变有解','差 1','差 2 及以上'],
                  display(TASKS[2],['lost','capped','invalid','to_no','from_no','one','more'])),
            '### 两项矩阵任务',
            '按行列位置统计数值改变的格数。末列单独统计失答中终点输出矩阵与输入矩阵完全相同的题数，与前面各列可重叠。']
    for j in (3,8):
        result.append(table([TASKS[j],'失答','长度停止','格式错误','错 1 格','错 2 格','错 ≥3 格','等于输入'],
                            display(TASKS[j],['lost','capped','invalid','one','two','more','copy'])))
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('raw',type=Path)
    archive(cli.parse_args().raw)

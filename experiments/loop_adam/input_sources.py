"""Recalculate response drift for both endpoints of the input mixture and a frozen probe."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

from experiments.lgr.metrics import digest, require
from experiments.lgr.report import save, table, text
from . import cumulative, frozen_response
from .report import HERE, HOSTS, read
from .transfer_report import sha


SOURCES={'adam':'仅 Adam','pooled':'两组各半','loop':'仅跨轮','frozen':'冻结底座'}


def contrast(rows,k,source,old=None):
    """The exit energy in the denominator is held fixed across all input sources."""
    require(source in SOURCES and 2<=k<=10 and (old is None or 1<=old<k),
            'Invalid measurement source or task')
    ids=range(1,k) if old is None else (old,)
    pair=cumulative.PAIR
    probe=pair if source=='pooled' else (source,)
    norm=math.fsum(rows[i,k,m,s]['energy'] for i in ids for m in pair for s in pair)/4
    require(math.isfinite(norm) and norm>0,'Invalid pooled denominator')
    ratios={m:math.fsum(rows[i,k,m,s]['response'] for i in ids for s in probe)/len(probe)/norm
            for m in cumulative.MODELS}
    return dict(denominator=norm,**ratios,reduction=ratios['adam']-ratios['loop'])


def crossing(adam,loop):
    """Solve for the Adam source weight at equality, if there is a unique solution in [0,1]."""
    if adam==loop or (adam<0 and loop<0) or (adam>0 and loop>0):
        return None
    return loop/(loop-adam)


def validate_probe(probe,records):
    checksum=digest({k:v for k,v in probe.items() if k!='checksum'})
    require(probe['checksum']==checksum and probe['driver']==sha(Path(frozen_response.__file__))
            and set(probe['rows'])==set(HOSTS) and len(probe['timing'])==9
            and math.isfinite(probe['elapsed']) and probe['elapsed']>0,'Altered frozen probe')
    for h in HOSTS:
        path=records/f'cumulative-{h}.json.gz'
        require(probe['archives'][h]==sha(path),'Wrong host or historical records')
        raw=read(path)
        total,detail=cumulative.verify(raw,h,records)
        for i,(item,b) in enumerate(zip(probe['timing'],raw['timing'],strict=True),1):
            require(item['old']==i and item['questions']==1600 and item['positions']==b['positions']
                    and len(item['moment'])==64 and all(c in '0123456789abcdef' for c in item['moment'])
                    and math.isfinite(item['seconds']) and item['seconds']>0,'Different frozen inputs')
        rows={(i,k,m,'frozen'):r for (i,k,m),r in frozen_response.check_rows(probe['rows'][h]).items()}
        rows.update({(r['old'],r['stage'],r['model'],r['source']):r for r in raw['rows']+raw['penalty']})
        require(len(rows)==405,'Missing model or input source')
        for v in total+detail:
            k,old=v['stage'],v['anchor']
            for s in SOURCES:
                record=contrast(rows,k,s,old)
                if s=='pooled':
                    require(all(math.isclose(record[m],v[m+'_relative'],rel_tol=1.e-12,abs_tol=1.e-13)
                                for m in cumulative.MODELS),'Original pooled response did not replicate')
                yield dict(host=h,stage=k,anchor=old,task=v['task'],source=s,**record,
                           retention_gain=v['retention_gain'])


def report(records=HERE/'records',out=HERE/'report',ingest=None):
    path=records/'frozen-response.json.gz'
    obj=json.loads(ingest.read_bytes()) if ingest else read(path)
    rows=list(validate_probe(obj,records))
    if ingest:
        raw=gzip.compress(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode(),mtime=0)
        require(not path.exists() or read(path)==obj,'Different probe already archived')
        if not path.exists():
            path.write_bytes(raw)
    out.mkdir(parents=True,exist_ok=True)
    save(out/'input-sources.csv',rows)
    summary=[]
    mixture=[]
    for host,label in HOSTS.items():
        effects={}
        for s,name in SOURCES.items():
            selected=[r for r in rows if r['host']==host and r['source']==s]
            cells=[r for r in selected if r['anchor'] is not None]
            last,=[r for r in selected if r['stage']==10 and r['anchor'] is None]
            effects[s]=last['reduction']
            better=[r for r in cells if r['reduction']>0]
            sign=Counter((r['retention_gain']>0)-(r['retention_gain']<0) for r in better)
            summary.append([label,name,*(f"{100*last[m]:.4f}" for m in cumulative.MODELS),
                            f"{100*last['reduction']:+.4f}",len(better),sign[1],sign[0],sign[-1]])
        alpha=crossing(effects['adam'],effects['loop'])
        mixture.append([label,f"{100*effects['loop']:+.4f}",f"{100*effects['adam']:+.4f}",
                        '无唯一交点' if alpha is None else f'{alpha:.6f}'])
    text(out/'input-sources.md',['# 固定适配权重，改变历史输入的来源',
        '[累计偏移](cumulative.md) · [事后测量方案](../README.md#对历史输入来源的敏感性) · [各阶段和逐任务数据](input-sources.csv) · [矢量图](figures/input-sources.pdf)',
        '同一宿主内，三种方法均相对自己刚学完时的映射计算平方响应差。表中前三个偏移数值为终点九项合计的百分比。分母固定为原实验两组历史输入和退出能量的等权组合。只替换分子的输入，终点减少列为 Adam 减跨轮，单位为百分点。CSV 用未乘 100 的比例记录偏移，保留增益的单位为百分点。',
        '每个宿主有 45 个旧任务与后续阶段的组合。末四列先计数跨轮偏移更小的组合，再在这些组合内统计跨轮组相对 Adam 的净保留变化。生成结果在不同输入口径之间保持不变。同一旧任务在各阶段重复评测。',
        table(['宿主','输入','Adam 偏移','跨轮偏移','正则偏移','终点减少','偏移更小','保留提高','持平','降低'],summary,2),
        '## 输入混合比例与终点排序',
        r'令 $\alpha$ 是 Adam 退出输入的权重，$1-\alpha$ 是跨轮退出输入的权重。每一项的平方响应差对输入二阶矩是线性的。因此终点偏移减少量满足 $G(\alpha)=\alpha G(1)+(1-\alpha)G(0)$。表中列出 $[0,1]$ 内两组偏移相等的位置。交点只用于描述敏感性。',
        table(['宿主','G(0)','G(1)','交点 α'],mixture),
        '![两种宿主的终点响应偏移差随历史输入来源的变化](figures/input-sources.png)',
        '冻结底座从未加载适配器权重。对前九项各 1,600 道训练题，分别按原生四轮和相同题内位置权重采集输入二阶矩。六条轨迹复用这 14,400 题次，各自的增量在前向结束后才用于计算。冻结输入与适配后的真实输入可能不同。测量未包含后续隐状态变化，也未修改训练或生成。',
        f"[冻结记录](../records/{path.name}) · [测量](../frozen_response.py) · [复算](../input_sources.py)　耗时 {obj['elapsed']/60:.1f} 分钟，记录 SHA-256 为 {sha(path)}。"])
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ingest',type=Path,help='Verified frozen.json from the GPU measurement')
    report(ingest=parser.parse_args().ingest)

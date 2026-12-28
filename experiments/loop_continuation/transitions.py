"""Retrospective same-question, same-position changes between first and terminal errors."""
from collections import Counter

import numpy as np

from . import factorial, evidence as ev
from .evidence import check


def compare(cases,scores):
    check(set(cases)==set(scores),"Each comparable position requires 16 readouts")
    first={}
    final={}
    for key,r in cases.items():
        k,q=key
        if r["first"]:
            check(q not in first,"Duplicate first loss")
            first[q]=key
        if r["final"]:
            check(k==10 and q not in final,"Invalid endpoint")
            final[q]=key
    parts=dict(only_first=len(first.keys()-final.keys()),only_final=len(final.keys()-first.keys()),
               same_stage=0,moved=0,matched=0)
    for d in range(1,5):
        for label in ("first","final","lost","gained"):
            parts[f"{label}_{d}"]=0
        for b in range(1,5):
            parts[f"min_{d}_{b}"]=0
    for q in first.keys()&final.keys():
        a,b=first[q],final[q]
        if a==b:
            parts["same_stage"]+=1
            continue
        if cases[a]["pos"]!=cases[b]["pos"]:
            parts["moved"]+=1
            continue
        parts["matched"]+=1
        early,late=scores[a]>0,scores[b]>0
        check(early.shape==late.shape==(16,) and not early[0] and not late[0]
              and early[-1] and late[-1],"Invalid switch outcomes")
        n,m=[min(j.bit_count() for j in range(1,16) if z[j]) for z in (early,late)]
        parts[f"min_{n}_{m}"]+=1
        for d,t in enumerate(factorial.SINGLES,1):
            parts[f"first_{d}"]+=int(early[t])
            parts[f"final_{d}"]+=int(late[t])
            parts[f"lost_{d}"]+=int(early[t] and not late[t])
            parts[f"gained_{d}"]+=int(late[t] and not early[t])
    check(sum(parts[k] for k in ("only_first","only_final","same_stage","moved","matched"))==
          len(first.keys()|final.keys()),"Inconsistent decomposition of distinct comparisons")
    return parts


def analyze(arm,folder=ev.RECORDS):
    d,_=ev.load(arm,"dev",False,folder)
    meta=ev.read(folder/f"{arm}-calls.json")
    raw=ev.unpack(folder/f"{arm}-calls.npz",meta["file"])
    all_counts=Counter()
    rows=[]
    for i in range(1,10):
        panel=raw[i]
        scores={(k,q):v for k,q,v in zip(panel["k"],panel["q"],panel["gap"],strict=True)}
        cases=factorial.cases(d[i],i)
        check(all(cases[k,q]["pos"]==p for k,q,p in
                  zip(panel["k"],panel["q"],panel["pos"],strict=True)),"Misaligned errors")
        counts=compare(cases,scores)
        rows.append(dict(arm=arm,i=i,**counts))
        all_counts.update(counts)
    return [dict(arm=arm,i=None,**all_counts),*rows]

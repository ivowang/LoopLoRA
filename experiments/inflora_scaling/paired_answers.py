"""Pair exact-match decisions by development question within the same Ouro CRG run."""
import gzip
import json
from zipfile import ZipFile

from experiments.ouro_crg_full_sft.common import digest
from .observations import matches
from .protocol import HERE, check, settings
from .scope import PLAIN, TRACK


def decisions(archive,folder,row):
    key = f'{folder}/{TRACK}/{row["budget"]}/eval/{row["step"]:06}/primary/{row["task"]}.jsonl.gz'
    items = [json.loads(line) for line in gzip.decompress(archive.read(key)).splitlines()]
    ids = [r["id"] for r in items]
    check(digest(items)==row["responses"] and digest(ids)==row["ids"] and
          len(set(ids))==len(items)==row["rows"]==256 and row["metric"]=="pass@1",
          "Unmatched CRG answers")
    check(all(type(r["correct"]) is bool and type(r["format_valid"]) is bool and
              (not r["correct"] or r["format_valid"]) and r["finish_reason"] in ("stop","length")
              for r in items) and 100*sum(r["correct"] for r in items)/len(items)==row["score"],
          "Unmatched CRG hits")
    return {r["id"]:r for r in items}


def changes(early,late):
    check(early.keys()==late.keys() and early,"Different immediate and final questions")
    now = {key for key,r in early.items() if r["correct"]}
    end = {key for key,r in late.items() if r["correct"]}
    lost = now - end
    return dict(rows=len(early),immediate=len(now),final=len(end),both=len(now & end),
                lost=len(lost),gained=len(end - now),neither=len(early)-len(now | end),
                lost_invalid=sum(not late[k]["format_valid"] for k in lost),
                lost_length=sum(late[k]["finish_reason"]=="length" for k in lost))


def paired_hits(arms,n,arm):
    """Use only authenticated diagonal and terminal responses. The last task is shared."""
    tasks = settings(TRACK)[2]
    t = len(tasks)
    if (n,t,arm) not in arms or (n,1,arm+"_immediate") not in arms:
        return []
    if arm=="plain":
        a = b = HERE/"plain/records"/f"{n}.zip"
        first = last = PLAIN
    else:
        check(arm=="inflora","Unexpected serial method")
        a = HERE/"diagonal/records"/TRACK/f"{n}.zip"
        b = HERE/"records"/TRACK/f"inflora-{n}.zip"
        first,last = "diagonal","inflora"
    rows = []
    with ZipFile(a) as start, ZipFile(b) as end:
        for i,task in enumerate(tasks,1):
            early, = arms[n,i,arm+"_immediate"]
            late = arms[n,t,arm][i-1]
            check(early["task"]==late["task"]==task and early["budget"]==late["budget"]==n
                  and (i<t or matches(early,late)),"Wrong task pair")
            terminal = decisions(end,last,late)
            initial = decisions(start,first,early) if i<t else terminal
            rows.append(dict(tag=TRACK,budget=n,method=arm,position=i,task=task,
                             **changes(initial,terminal),immediate_model=early["model"],final_model=late["model"]))
    return rows

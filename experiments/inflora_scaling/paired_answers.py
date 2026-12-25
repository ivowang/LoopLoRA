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
    result = {r["id"]:r["correct"] for r in items}
    check(all(type(v) is bool for v in result.values()) and
          100*sum(result.values())/len(result)==row["score"],"Unmatched CRG hits")
    return result


def changes(early,late):
    check(early.keys()==late.keys() and early,"Different immediate and final questions")
    now = {key for key,hit in early.items() if hit}
    end = {key for key,hit in late.items() if hit}
    return dict(rows=len(early),immediate=len(now),final=len(end),both=len(now & end),
                lost=len(now - end),gained=len(end - now),neither=len(early)-len(now | end))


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

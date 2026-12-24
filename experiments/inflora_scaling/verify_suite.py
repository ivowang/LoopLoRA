"""Offline, read-only check of one completed model and benchmark, including both axes."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import control_records, records, report, trace_formats
from .extra import records as supplemental
from .extra.schedule import EXTRA, EXTRA_DIR, PANEL
from .protocol import GRID, HERE, TAGS, check, inputs, read_csv, settings


def tables(tag):
    """Recompute into a fresh directory, never overwriting results during verification."""
    published = report.REPORT
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        with patch.object(report,"REPORT",folder), patch.object(trace_formats,"REPORT",folder):
            if tag.endswith("-trace"):
                trace_formats.run(tag,final=True)
            counts = report.generate(tag,final=True)
        for path in (folder/tag).iterdir():
            current = published/tag/path.name
            check(current.read_bytes()==path.read_bytes(),f"Stale output: {current}")
        for name,expected in (("means",read_csv(folder/tag/"averages.csv")),
                              ("progress",[{k:str(v) for k,v in counts.items()}])):
            rows = [r for r in read_csv(published/(name+".csv")) if r["tag"]==tag]
            check(rows==expected,f"Stale {name} table for {tag}")
    return counts


def verify(tag):
    t = len(settings(tag)[2])
    pairs = len(GRID)+len(PANEL)*(t-1)
    jobs = [(n,None) for n in GRID]+[(None,k) for k in range(1,t)]
    extra = [(n,None) for n in EXTRA]+[(None,k) for k in range(1,t)]
    archives = {records.archive(tag,n,k) for n,k in jobs}
    check(set((HERE/"records"/tag).glob("*.zip"))==archives,"Missing or unexpected run archive")
    additional = {supplemental.archive(tag,n,k) for n,k in extra}
    check(set((EXTRA_DIR/"records"/tag).glob("*.zip"))==additional,"Wrong additional archives")
    old = control_records.verify(tag)
    total,answers = old["models"],old["answers_per_pass"]
    for source,selections in ((records,jobs),(supplemental,extra)):
        for n,k in selections:
            r = source.verify(tag,n,k,source.archive(tag,n,k))
            total += r["checkpoints"]
            answers += r["answers_per_pass"]
    counts = tables(tag)
    check(total==2*pairs and counts["points"]==pairs and counts["exposure"]==len(GRID)
          and counts["prefix"]==len(PANEL)*t,"Incomplete comparison grid")
    check(answers==total*sum(map(len,inputs(tag,"dev"))),"Incomplete development coverage")
    return dict(tag=tag,pairs=pairs,new_runs=len(jobs)+t-1,models=total,answers_per_pass=answers)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("tag",choices=TAGS)
    print(verify(parser.parse_args().tag))

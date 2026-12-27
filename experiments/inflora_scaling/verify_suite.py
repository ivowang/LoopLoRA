"""Offline, read-only check of one completed model and benchmark, including both axes."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import control_records, records, report, trace_formats
from .extra import records as supplemental
from .extra.schedule import EXTRA, EXTRA_DIR
from .diagonal import records as diagonal
from .plain import records as plain
from .protocol import GRID, HERE, TAGS, check, inputs, read_csv, settings
from .scope import TRACK, budgets, count


def tables(tag):
    """Recompute into a fresh directory, never overwriting results during verification."""
    published = report.REPORT
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        with patch.object(report,"REPORT",folder), patch.object(trace_formats,"REPORT",folder):
            if tag.endswith("-trace"):
                trace_formats.run(tag,final=True)
            counts = report.generate(tag,final=True)
        for path in folder.rglob("*"):
            if path.is_file():
                current = published/path.relative_to(folder)
                check(current.is_file() and current.read_bytes()==path.read_bytes(),f"Stale output: {current}")
        if tag!=TRACK:
            check(not (published/"tables"/tag/"serial.csv").exists() and
                  not (published/"task-count"/tag).exists() and not any((published/"figures"/tag).glob("prefix*")),
                  "Stale task-count reports")
        for name,expected in (("means",read_csv(folder/"tables"/tag/"averages.csv")),
                              ("progress",[{k:str(v) for k,v in counts.items()}])):
            rows = [r for r in read_csv(published/"tables"/(name+".csv")) if r["tag"]==tag]
            check(rows==expected,f"Stale {name} table for {tag}")
    return counts


def verify(tag):
    t = len(settings(tag)[2])
    pairs = count(tag)
    proper = [(None,k) for k in range(1,t)] if tag==TRACK else []
    jobs = [(n,None) for n in GRID]+proper
    extra = [(n,None) for n in EXTRA]+proper if tag==TRACK else []
    archives = {records.archive(tag,n,k) for n,k in jobs}
    key = "*.zip" if tag==TRACK else "inflora-*.zip"
    check(set((HERE/"records"/tag).glob(key))==archives,"Missing or unexpected run archive")
    if tag==TRACK:
        additional = {supplemental.archive(tag,n,k) for n,k in extra}
        check(set((EXTRA_DIR/"records"/tag).glob("*.zip"))==additional,"Wrong additional archives")
        check(set((HERE/"plain/records").glob("*.zip"))=={plain.archive(n) for n in GRID},
              "Wrong plain LoRA archives")
    check(set((HERE/"diagonal/records"/tag).glob("*.zip"))=={diagonal.archive(tag,n) for n in GRID},
          "Wrong immediate score archives")
    old = control_records.verify(tag)
    total,answers = old["models"],old["answers_per_pass"]
    for source,selections in ((records,jobs),(supplemental,extra)):
        for n,k in selections:
            r = source.verify(tag,n,k,source.archive(tag,n,k))
            total += r["checkpoints"]
            answers += r["answers_per_pass"]
    size = sum(map(len,inputs(tag,"dev")))
    immediate = [diagonal.verify(tag,n) for n in GRID]
    check(all(r["tasks"]==t and r["answers_per_pass"]==size for r in immediate),
          "Incomplete immediate coverage")
    added = [plain.verify(n) for n in GRID] if tag==TRACK else []
    extra_answers = sum(r["answers_per_pass"] for r in added)
    if tag==TRACK:
        check(extra_answers==147456 and sum(r["checkpoints"] for r in added)==90,
              "Incomplete plain LoRA coverage")
    first_task = {r["budget"]:{key:r["single_task"][key] for key in
                  ("same_factors","same_projection","changed_tasks")} for r in added if r["single_task"]}
    check(set(first_task)==set(budgets(tag)),"Missing first-task comparisons")
    counts = tables(tag)
    check(total==2*pairs and counts["points"]==pairs and counts["exposure"]==len(GRID)
          and counts["prefix"]==len(budgets(tag))*t,"Incomplete comparison grid")
    check(answers==total*size,"Incomplete development coverage")
    return dict(tag=tag,pairs=pairs,plain=counts["plain"],new_runs=len(jobs)+len(proper)+len(added),
                models_in_pairs=total+counts["plain"],comparison_answers_per_pass=answers,
                inflora_immediate_tasks=len(immediate)*t,plain_answers_per_pass=extra_answers,
                plain_first_task=first_task)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("tag",choices=TAGS)
    print(verify(parser.parse_args().tag))

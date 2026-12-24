"""Three nested budgets per prefix. Leave the original two-stop jobs untouched."""
from random import Random

from experiments.ouro_crg_full_sft.common import digest, read, sha
from ..prefix import Prefix, assign, compare, indices, selection
from ..protocol import (DOC, HERE, LONG, SEED, TAGS, check, csv_file, lengths, plan,
                        read_csv, rep, root, schedule_tag, settings)

EXTRA = (4000,16000,64000)
PANEL = EXTRA + LONG
EXTRA_DIR = HERE/"extra"


def sources():
    names = ("extra/recover.py","extra/runtime.py","extra/schedule.py","extra/series.py",
             "train.py","ledger.py","evaluate.py","merge.py","audit.py")
    return {name:sha(HERE/name) for name in names}


def binding():
    refs = sources()
    check(refs==read(EXTRA_DIR/"sources.json"),"Changed supplemental producer")
    return digest(refs)


def stages_for_report(tag,n):
    total = len(settings(tag)[2])
    return tuple(range(1,total+1)) if n in PANEL else (total,)


def proper(tag,k):
    check(0<k<len(settings(tag)[2]),"Only proper task prefixes")


def mixed_home(tag,k):
    proper(tag,k)
    return root()/"extra-lora"/tag/f"{k:02}"


def recovered_home(tag,n):
    check(n in EXTRA and tag in TAGS,"Unknown original run")
    return root()/"recovered"/tag/str(n)


def point(tag,n,k):
    check(n in EXTRA,"Unexpected budget")
    return next(r for r in read_csv(DOC/"prefixes-extra.csv")
                if r["tag"]==tag and int(r["budget"])==n and int(r["k"])==k)


def stream(tag,k,*,plans=None):
    """Use exactly the rows added since the preceding stop, with one continuous AdamW."""
    proper(tag,k)
    rng = Random(2000003*SEED)
    plans = plans or [plan(tag,n) for n in EXTRA]
    previous = [[] for _ in range(k)]
    batches,outputs = [],{}
    for n,serial in zip(EXTRA,plans,strict=True):
        target = selection(serial.batches,k)
        added = []
        current = [[] for _ in range(k)]
        for batch in target:
            j = batch[0][0]
            check(all(t==j for t,_ in batch),"Mixed rows in serial input")
            current[j].append(batch)
        for old,new in zip(previous,current,strict=True):
            check(len(old)<len(new) and old==new[:len(old)],"Not nested within task")
            added.extend(new[len(old):])
        batches.extend(assign(added,k,rng))
        compare(target,batches,k)
        check(serial.ends[len(batches)]==k,"Stop outside the original stage")
        outputs[len(batches)] = n
        previous = current
    return Prefix(batches,outputs,digest(batches))


def audit():
    from experiments.peft_replication.ledger import micro_count
    rows,trials = [],[]
    anchors = {(r["tag"],int(r["budget"]),int(r["stage"])):r for r in read_csv(DOC/"stages.csv")}
    for tag in TAGS:
        tasks = settings(tag)[2]
        plans = [plan(tag,n) for n in EXTRA]
        sizes = lengths(tag)
        for k,task in enumerate(tasks,1):
            reuse = k==len(tasks)
            q = rep.plan(schedule_tag(tag),"mixed") if reuse else stream(tag,k,plans=plans)
            for n,serial in zip(EXTRA,plans,strict=True):
                g = list(serial.ends)[k-1]
                joint,original = q.batches[:g],serial.batches[:g]
                check(serial.ends[g]==k and q.outputs[g]==n,"Incorrect stop")
                compare(original,joint,k)
                ids = indices(joint,k)
                for t,seq in enumerate(ids,1):
                    check(digest(seq)==anchors[tag,n,t]["indices_sha256"],"Series A row IDs")
                count = sum(map(len,joint))
                tokens = sum(sizes[t][j][1] for b in joint for t,j in b)
                anchor = anchors[tag,n,k]
                check((count,tokens,g)==tuple(int(anchor[a]) for a in
                      ("cumulative_examples","target_tokens","step")),"Stage budget differs")
                rows.append(dict(tag=tag,budget=n,k=k,last_task=task,actual_examples=count,
                                 updates=g,target_tokens=tokens,
                                 min_tasks_per_update=min(len({t for t,_ in b}) for b in joint),
                                 reused=int(reuse),mixed_sha256=digest(joint),inflora_sha256=digest(original),
                                 per_task_sha256=digest(ids)))
            if not reuse:
                micro = sum(1 if tag=="ouro-crg" else
                            micro_count(tag,(sizes[t][j][0] for t,j in b),native=True)
                            for b in q.batches)
                last = rows[-1]
                trials.append(dict(tag=tag,method="lora",budget=None,prefix=k,
                                   examples=last["actual_examples"],updates=len(q.batches),
                                   target_tokens=last["target_tokens"],train_microbatches=micro,
                                   calibration_rows_per_pass=0,checkpoints=len(EXTRA),
                                   schedule_sha256=q.key))
        print(tag,"matched",len(EXTRA)*len(tasks),"stages")
    check(len(rows)==108 and sum(r["reused"] for r in rows)==12 and len(trials)==32,
          "Extra grid differs")
    csv_file(DOC/"prefixes-extra.csv",rows)
    csv_file(DOC/"trials-extra.csv",trials)
    print({k:sum(r[k] for r in trials) for k in
           ("examples","updates","target_tokens","train_microbatches","checkpoints")})


if __name__=="__main__":
    audit()

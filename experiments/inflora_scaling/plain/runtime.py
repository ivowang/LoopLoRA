"""Supply the serial batch order to the identical LoRA learner used in the mixed control.

In the frozen learner the flag called "mixed" selects a single plain LoRA and
one continuous optimizer, as opposed to task-local InfLoRA. It does not choose
examples. Here we bind the curriculum explicitly and audit each update.
"""
from contextlib import contextmanager
from unittest.mock import patch

from experiments.ouro_crg_full_sft.common import digest, read, sha
from .. import evaluate, ledger, train
from ..extra.schedule import binding as shared_binding
from ..protocol import DOC, GRID, HERE, check, inputs, plan, read_csv, root, settings
from ..scope import TRACK, PLAIN, includes

DIR = HERE/"plain"
T = len(settings(TRACK)[2])
_ORIGINAL_MANIFEST = train.manifest
_NATIVE_SOURCE = evaluate.source


def sources():
    return dict(shared=shared_binding(),scope=sha(HERE/"scope.py"),runtime=sha(DIR/"runtime.py"),
                series=sha(DIR/"series.py"),trial_plan=sha(DOC/"sequential-lora.csv"),
                data=sha(DOC/"active-stages.csv"),decoder=digest(evaluate.code_id()))


def binding():
    refs = sources()
    check(read(DIR/"sources.json")==refs,"Changed sequential LoRA sources")
    return digest(refs)


def home(n):
    check(n in GRID,"Unexpected budget")
    return root()/PLAIN/TRACK/str(n)


def point(tag,n,k):
    check(tag==TRACK and n in GRID and 1<=k<=T,"Outside Ouro CRG scope")
    row = next(r for r in read_csv(DOC/"active-stages.csv")
               if r["tag"]==tag and int(r["budget"])==n and int(r["k"])==k)
    return dict(row,actual_examples=row["examples"])


def schedule(n):
    q = plan(TRACK,n)
    trial = next(r for r in read_csv(DOC/"sequential-lora.csv") if int(r["budget"])==n)
    labels = {g:(n,k) for g,k in q.ends.items()}
    check(list(q.ends.values())==list(range(1,T+1)) and list(q.ends)[-1]==len(q.batches)
          and trial["method"]==PLAIN and trial["tag"]==TRACK
          and int(trial["updates"])==len(q.batches) and trial["schedule_sha256"]==q.key
          and q.key==digest(q.batches),"Wrong serial data plan")
    last = count = 0
    for g,k in q.ends.items():
        stage = q.batches[last:g]
        rows = [j for b in stage for _,j in b]
        count += len(rows)
        ref = point(TRACK,n,k)
        check(len(rows)*T==n and all(b and all(t==k-1 for t,_ in b) for b in stage)
              and digest(rows)==ref["indices_sha256"] and ref["task"]==settings(TRACK)[2][k-1]
              and (count,g)==(int(ref["examples"]),int(ref["updates"]))
              and int(ref["full_evaluation"])==includes(TRACK,n,k),"Unmatched task boundary")
        last = g
    check(count==n and trial["target_tokens"]==ref["target_tokens"],"Wrong total exposure")
    return q,labels


@contextmanager
def serial(n):
    """Bind only order, save points, and manifest. The native AdamW step stays untouched."""
    signature = binding()
    def job(tag,budget,width):
        check(tag==TRACK and budget is None and width==T,"One plain adapter over all ten tasks")
        return home(n),*schedule(n)
    def manifest(tag,budget,width,q,labels):
        spec = _ORIGINAL_MANIFEST(tag,budget,width,q,labels)
        check(spec["method"]=="lora" and spec["rank"]==8 and spec["lr"]==.0003 and
              spec["pilot"]==sha(HERE/"preflight"/TRACK/"lora.json") and
              signature==binding(),"Plain LoRA recipe drift")
        return dict(spec,method=PLAIN,budget=n,producer=signature,order="serial",
                    optimizer="continuous_adamw",calibration=False)
    with (patch.object(train,"job",job),patch.object(train,"manifest",manifest),
          patch.object(train,"point",point),patch.object(ledger,"job",job),
          patch.object(ledger,"manifest",manifest),patch.object(ledger,"point",point)):
        yield


def fit(n,stop=None):
    with serial(n):
        train.train(TRACK,None,T,stop)


def resolve(n,*,tensors=False):
    with serial(n):
        where,cuts,cal = ledger.verify_run(TRACK,None,T,tensors=tensors,final=tensors)
    check(where==home(n) and not cal and list(cuts)==[(n,k) for k in range(1,T+1)],
          "Incomplete plain curriculum")
    for (_,k),r in cuts.items():
        ref = point(TRACK,n,k)
        check(r["stage"]==1 and r["step"]==r["optimizer_step"]==r["micro"]==int(ref["updates"])
              and r["closed"] is None and int(ref["examples"])==r["examples"]
              and int(ref["target_tokens"])==r["tokens"],"Optimizer reset or budget mismatch")
    return where,cuts


def source(tag,n,k,lora,r,kind,task,rows):
    check(tag==TRACK and lora,"Not a serial LoRA decoder")
    return dict(_NATIVE_SOURCE(tag,n,k,lora,r,kind,task,rows),method=PLAIN)


def positions(n,k):
    check(n in GRID and 1<=k<=T,"Wrong task")
    return list(range(T)) if includes(TRACK,n,k) else [k-1]


def decode(n,k,kind):
    where,cuts = resolve(n)
    model,bench,tasks,depth = settings(TRACK)
    ids = positions(n,k)
    dev = inputs(TRACK,"dev")
    def locate(tag,budget,stage,lora):
        check((tag,budget,stage,lora)==(TRACK,n,k,True),"Wrong model requested")
        return where,cuts[n,k]
    def select(tag):
        check(tag==TRACK,"Wrong benchmark")
        return model,bench,tuple(tasks[j] for j in ids),depth
    def dataset(tag,split):
        check(tag==TRACK and split=="dev","Wrong split")
        return [dev[j] for j in ids]
    with (patch.object(evaluate,"cut",locate),patch.object(evaluate,"source",source),
          patch.object(evaluate,"settings",select),patch.object(evaluate,"inputs",dataset)):
        evaluate.evaluate(TRACK,n,k,True,kind)

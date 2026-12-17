"""Read-only reproduction of a committed Ouro calibration from frozen branches."""
from argparse import ArgumentParser
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch
import torch
from experiments.ouro_crg_full_sft.common import read, sha, write
from experiments.ouro_peft_order.train import factors, save
from . import engine
from .evidence import chain, directory
from .protocol import ARMS, SEED, check, plan, root


def committed(tag, arm, stage):
    """Bind one current resume image to the immutable record at the requested boundary."""
    home = directory(tag,arm)
    schedule = plan(tag,arm)
    boundary = next(step for step,s in schedule.ends.items() if s == stage)
    anchor = home/'records'/f'{boundary:06}.json'
    tip = read(home/'latest.json')
    check(tip['step'] >= boundary, "Stage not committed")
    payload = (home/'resume'/f"{tip['step']:06}.pt").read_bytes()
    check(hashlib.sha256(payload).hexdigest() == tip['sha256'], "Damaged state")
    path = home/'records'/f"{tip['step']:06}.json"
    check(sha(path) == tip['record'] and read(path)['restart'] == tip['sha256'], "Resume link")
    chain(tag, arm)
    state = torch.load(BytesIO(payload), map_location='cpu', weights_only=True)
    check(state['step'] == tip['step'] and state['signature'] == tip['signature'], "Resume identity")
    rec = read(anchor)
    weights = {n: {'all': {'branches': v['all']['branches'][:stage], 'history': []}}
               for n,v in state['weights'].items()}
    check(rec['branches'] == engine.hashes(weights) and rec['stage'] == stage, "Frozen branch drift")
    hist = [h[:stage] for h in state['history']]
    check(all(len(h) == stage for h in hist), "Incomplete historical readout")
    return rec, weights, hist, sha(anchor), tip


def column_hash(matrices):
    h = hashlib.sha256()
    for m in matrices:
        check(m.dtype==torch.float32 and m.shape==(2048,24) and torch.isfinite(m).all(), "Fisher column")
        h.update(m.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def replay(arm, stage):
    tag = 'ouro-trace'
    rec, weights, hist, anchor, tip = committed(tag,arm,stage)
    orig = rec['calibration']
    backend = engine.initialize(tag)
    data = engine.train_data(tag, backend)
    e = engine.Engine(tag,False,backend)
    e.stage = stage
    e.bank.restore(weights)
    for part, previous in zip(e.bank.parts(), hist, strict=True):
        part.history = [h.to(part._anchor, copy=True) for h in previous[:-1]]
        part._active = True
        part.branches[-1].requires_grad_(True)
    dest = root()/'diagnostics'/tag/'calibration'/arm/f'{stage:02d}'
    dest.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix=f"{tip['step']:06}-", dir=dest))
    print("Replay directory", work)
    solve = engine.principal
    captured = []
    calls = 0

    def observe(original, rows, rank, record):
        nonlocal calls
        calls += 1
        def collect(matrix, value, meta):
            source = matrix.detach().cpu().contiguous().clone()
            kept = value.detach().cpu().contiguous().clone()
            name = f'{len(captured):03d}.pt'
            checksum = save(work/name, dict(matrix=source, kept=kept))
            captured.append(dict(sha256=checksum, call=calls, file=name,
                                 input_sha256=hashlib.sha256(source.numpy().tobytes()).hexdigest(),
                                 output_sha256=hashlib.sha256(kept.numpy().tobytes()).hexdigest(), **meta))
            record(matrix, value, meta)
        return solve(original, rows, rank, collect)
    examples = [data[stage-1][i] for i in orig['indices']]
    with patch.object(engine, 'principal', observe):
        info = e.calibrate(examples)
    e.check_base()
    check(engine.hashes(factors(e.bank)) == rec['branches'], "Calibration changed branches")
    check(set(info) | {'task','indices'} == set(orig) and len(captured) == len(orig['retries']) and
          all(json.loads(json.dumps(v)) == orig[k] for k,v in info.items() if k!='seconds'),
          "Calibration receipt changed")
    got = [part.history[-1].detach().cpu() for part in e.bank.parts()]
    expected = [h[-1] for h in hist]
    check(len(got) == 48 and all(torch.equal(a,b) for a,b in zip(expected,got,strict=True)),
          "Calibration matrix changed")
    check(column_hash(got) == column_hash(expected), "Changed Fisher bytes")
    report = dict(tag=tag, arm=arm, stage=stage, task=orig['task'], record=anchor, rows=orig['rows'],
                  step=rec['step'], snapshot=tip, seed=SEED*1009+stage+7, principal_calls=calls,
                  code=sha(Path(__file__)), gpu=str(torch.cuda.get_device_properties(0).uuid),
                  tokens=orig['tokens'], branches=rec['branches'], columns_sha256=column_hash(got),
                  matrices=len(got), exact=True, replayed_fallbacks=captured)
    write(work/'replay.json', report)
    print(json.dumps(report,sort_keys=True))


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('arm', choices=ARMS[1:])
    cli.add_argument('stage', type=int, choices=range(1,9))
    args = cli.parse_args()
    replay(args.arm,args.stage)

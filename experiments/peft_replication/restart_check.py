"""Compare overlapping logs on each restart and independent runs across GPUs."""
import json
from experiments.ouro_crg_full_sft.common import digest, read, sha, write
from .evidence import chain, directory, prepared
from .protocol import HERE, check, root

TAG = "ouro-trace"


def overlap(arm, start, steps, *, prior=0, tag=TAG):
    chain(tag, arm)
    schedule, _ = prepared(tag, arm)
    runs = []
    last = steps[-1]
    for line in (root()/'logs'/f'{tag}-{arm}.log').read_text().splitlines():
        if not line.startswith('{"time":'):
            continue
        r = json.loads(line)
        if r['event'] == 'loading':
            if len(runs) == 2:
                break
            if not runs and r['start'] < prior:
                continue
            check(r['tag'] == tag and r['arm'] == arm and r['start'] == (prior if not runs else start),
                  "Unexpected loading point")
            runs.append({})
        if runs and r['event'] == 'progress' and r['step'] > start:
            check(r['arm'] == arm and r['step'] not in runs[-1], "Ambiguous progress line")
            runs[-1][r['step']] = (r['examples'], r['stage'], r['ce'])
    check(len(runs) == 2 and tuple(runs[0]) == steps and
          all(runs[1].get(g) == obs for g,obs in runs[0].items()),
          "Repeated progress missing or changed across launches")
    records = directory(tag, arm)/'records'
    done = read(directory(tag, arm)/'latest.json')['step']
    check(done >= last, "Overlapping segment not yet committed")
    updates, files = {}, []
    for f in sorted(records.glob('*.json')):
        if start < int(f.stem) <= done:
            rec = read(f)
            files.append(sha(f))
            updates.update({r['g']: r for r in rec['updates']})
            if rec['step'] >= last:
                break
    points = []
    for g, (count, stage, ce) in runs[0].items():
        check(ce == round(updates[g]['ce'], 6) and
              count == sum(map(len, schedule.batches[:g])) and
              stage == 1 + sum(boundary < g for boundary in schedule.ends),
              "Repeated log disagrees with committed update or schedule")
        points.append(dict(step=g, examples=count, stage=stage, ce_6dp=ce))
    check(points and points[-1]['step'] == last, "Last common progress record missing")
    return dict(arm=arm, previous_start=prior, restart_step=start, restart_record=sha(records/f'{start:06}.json'),
                later_records=files, repeated_printed_values=points)


def first_prefix(arms):
    seen, identities = [], []
    for arm in arms:
        chain(TAG, arm)
        f = directory(TAG, arm)/'records'/'000128.json'
        r = read(f)
        check(r['step'] == 128 and r['stage'] == 1 and r['optimizer_step'] == 128 and
              len(r['updates']) == 128 and len(r['branches']) == 1, "Different initial segment")
        identities.append(dict(factors=r['branches'][0], updates=digest(r['updates']),
                               examples=r['examples'], tokens=r['tokens']))
        seen.append(dict(arm=arm, gpu=r['gpu'], record=sha(f)))
    check(all(x == identities[0] for x in identities), "Training diverged across cards")
    return dict(**identities[0], runs=seen)


def main():
    restarts = [overlap('mixed', 6528, (6550,6575,6600,6625)),
                overlap('cl032', 1920, (1925,1950,1975,2000,2025,2030)),
                overlap('cl512', 10368, (10375,)),
                overlap('mixed', 7808, (7825,), prior=6528),
                overlap('cl064', 1280, (1300,1325)),
                overlap('cl512', 10752, (10775,10800,10825,10850), prior=10368)]
    prefix = first_prefix(['cl016', 'cl032', 'cl064', 'cl128', 'cl256', 'cl512'])
    write(HERE/'diagnostics'/TAG/'restart.json', dict(restarts=restarts, first_128_updates=prefix))
    print("Verified", sum(len(r['repeated_printed_values']) for r in restarts), "logged steps and",
          len(prefix["runs"]), "independent prefixes")


if __name__ == "__main__":
    main()

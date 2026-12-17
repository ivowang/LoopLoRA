"""Extra CPU checks on the first restart and on independent runs across GPUs."""
import json
from experiments.ouro_crg_full_sft.common import digest, read, sha, write
from .evidence import chain, directory
from .protocol import HERE, check, root

TAG = "ouro-trace"


def overlap(arm, start, last):
    chain(TAG, arm)
    values = {}
    for line in (root()/'logs'/f'{TAG}-{arm}.log').read_text().splitlines():
        if not line.startswith('{"time":'):
            continue
        r = json.loads(line)
        if r['event'] == 'progress' and start < r['step'] <= last:
            values.setdefault(r['step'], []).append((r['examples'], r['stage'], r['ce']))
    records = directory(TAG, arm)/'records'
    check(values and last in values, "No overlapping log points")
    done = read(directory(TAG, arm)/'latest.json')['step']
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
    for g, data in sorted(values.items()):
        count, stage, ce = data[0]
        if len(data) == 1:
            continue
        check(len(set(data)) == 1 and ce == round(updates[g]['ce'], 6), "Repeated log disagreement")
        points.append(dict(step=g, examples=count, stage=stage, ce_6dp=ce))
    check(points and points[-1]['step'] == last, "Last common progress record missing")
    return dict(arm=arm, restart_step=start, restart_record=sha(records/f'{start:06}.json'),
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
    restarts = [overlap('mixed', 6528, 6625), overlap('cl032', 1920, 2030), overlap('cl512', 10368, 10375)]
    prefix = first_prefix(['cl016', 'cl032', 'cl064', 'cl128', 'cl256', 'cl512'])
    write(HERE/'diagnostics'/TAG/'restart.json', dict(restarts=restarts, first_128_updates=prefix))
    print("Verified", sum(len(r['repeated_printed_values']) for r in restarts), "logged steps and",
          len(prefix["runs"]), "independent prefixes")


if __name__ == "__main__":
    main()

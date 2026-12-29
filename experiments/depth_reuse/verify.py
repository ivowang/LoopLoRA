"""Read-only public release audit and optional local file comparisons."""
import argparse
import gzip
import json
from pathlib import Path

from . import errors, figures, forecast_report, locality_report, paper, report as r, stop_probe


def paper_check(path, body):
    source = path.read_text()
    r.require(paper.replace(source,body)==source, 'Paper §4.21 differs from verified measurements')


def run():
    data = r.collect(strict=True)
    r.check_additions(data)
    r.check_masks(data)
    r.check_orthogonal(data)
    r.check_last_call(data)
    r.check_restarts(data)
    r.check_switches(data)
    for group in ('crg','trace'):
        rows = sum(data[group][arm]['count'] for arm in r.s.MAIN)
        print(f"{group}: {len(r.s.MAIN)} primary configurations, {rows:,} evaluated rows",flush=True)
    forecast_report.run(check=True)
    locality_report.render(check=True)
    errors.render(data['crg'],check=True)
    print('Forecast, locality and error records match.',flush=True)
    plots = figures.generate(data,check=True)
    print(f'{plots} PDF and PNG pairs match.',flush=True)
    files = r.render(data,check=True)
    paper_check(r.l.REPO/'paper.md',paper.body(data))
    print(f'{files} report files and the generated results in paper §4.21 match.',flush=True)


def verify_file(path, fingerprint):
    r.require(r.l.sha(path)==fingerprint,f'Different local file {path}')


def local_files(root):
    """Compare the 256k local stage files and raw outputs with text-free score archives."""
    for key,(tag,packed) in r.l.GROUPS.items():
        group = 'depth-reuse-ouro-packed-101' if packed else 'depth-reuse-ouro-101'
        methods = list(r.s.allowed(key))
        if key=='trace':
            methods.extend(stop_probe.PROBES)
        stages = cells = rows = 0
        for method in methods:
            if key=='crg' and method in r.s.FROZEN:
                continue
            folder = root/group/tag/'256000'/method
            archive = r.l.load(r.l.ROOT/key/f'{method}-scores.json.gz')
            data = archive['scores']
            r.require(data['arm']==method and data['complete'] and
                      r.l.read(folder/'manifest.json')==archive['manifest'], f'Different run at {folder}')
            for stage in data['stages']:
                checkpoint = folder/f"stage-{stage['stage']}.pt"
                r.require(stage==r.l.read(checkpoint.with_suffix('.json')), f'Different stage at {checkpoint}')
                verify_file(checkpoint,stage['weights'])
                stages += 1
            for item in data['cells']:
                prefix = folder/'eval'/f"stage-{item['k']}"
                raw = prefix/(item['task']+'.jsonl.gz')
                verify_file(prefix/(item['task']+'.json'),item['receipt'])
                verify_file(raw,item['sha256'])
                with gzip.open(raw,'rt') as reader:
                    decoded = [json.loads(line) for line in reader]
                r.require(r.l.digest(decoded)==item['rows_sha256'] and len(decoded)==item['rows']
                          and [x['id'] for x in decoded]==item['item_ids']
                          and [len(x['token_ids']) for x in decoded]==item['tokens']
                          and [int(x['finish_reason']=='length') for x in decoded]==item['length'],
                          f'Changed generation at {raw}')
                cells += 1
                rows += len(decoded)
        print(f'{key}: {stages} checkpoints, {cells} cells, {rows:,} generations match.',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-files',type=Path,metavar='DATA_ROOT',
                        help='Only compare local 256k files against the release receipts')
    args = parser.parse_args()
    if args.local_files is None:
        run()
    else:
        local_files(args.local_files)

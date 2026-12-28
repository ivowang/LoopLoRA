"""Recompute the full ten-run report from Git records without training data or GPU access."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import adjacent, cumulative, errors, input_sources, jug_prefix, motion, report, transfer_eval, transfer_report


def check_scope(data):
    if tuple(data['arms']) != report.ORDER or data['through'] != 10:
        raise ValueError('Full ten-arm motion archive required')


def check_receipt(host,config,series,receipt):
    """Match the published score upload receipt without contacting SwanLab."""
    sig=report.digest(config)
    expected=dict(name=f'loop-adam-{host}-scores-256k',signature=sig,project='loora',
                  run_id='looplora_'+hashlib.sha256(sig.encode()).hexdigest()[:20],
                  metrics=len(set().union(*series.values())),scalars=sum(map(len,series.values())),
                  state='FINISHED',series=report.digest(series))
    if (config['host']!=host or config['series']!=expected['series'] or receipt!=expected
            or (expected['metrics'],expected['scalars'])!=(65,645)):
        raise ValueError(f'Different score receipt for {host}')
    return expected['scalars']


def build(out,draw):
    records=report.HERE/'records'
    if out.exists():
        raise FileExistsError(out)
    check_scope(json.loads((records/'motion.json').read_bytes()))
    out.mkdir(parents=True,exist_ok=False)
    for make in (report.run, motion.run, errors.run, jug_prefix.report, adjacent.report, transfer_report.run,
                 transfer_eval.report, cumulative.report, input_sources.report):
        make(records=records,out=out)
    if draw:
        from . import figures
        figures.run(records=records,report=out)


def compare(published,rebuilt,draw):
    def files(folder):
        return {p.relative_to(folder) for p in folder.rglob('*')
                if p.is_file() and (draw or p.relative_to(folder).parts[0]!='figures')}
    expected,actual=files(published),files(rebuilt)
    changed={p for p in expected & actual if (published/p).read_bytes()!=(rebuilt/p).read_bytes()}
    differences=changed | (expected ^ actual)
    if differences or not expected:
        raise ValueError('Report mismatch: '+', '.join(str(p) for p in sorted(differences)))
    return len(expected)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--figures',action='store_true',help='Include PNG, PDF and the figures index')
    cli.add_argument('--out',type=Path,help='Keep a copy in a new directory instead of checking the published files')
    args=cli.parse_args()
    if args.out:
        build(args.out,args.figures)
        print('Wrote',args.out)
        return
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)/'report'
        build(folder,args.figures)
        n=compare(report.HERE/'report',folder,args.figures)
        print('Verified',n,'files from the ten training and evaluation records plus diagnostics')
        from .score_tracking import archived
        total=0
        for host in report.HOSTS:
            receipt=json.loads((report.HERE/'records'/f'scores-{host}.json').read_bytes())
            total+=check_receipt(host,*archived(host),receipt)
        print('Matched both evaluation receipts covering',total,'scalars')


if __name__=='__main__':
    main()

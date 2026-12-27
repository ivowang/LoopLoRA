"""Keep an orphaned restart journal intact and make repeated pause targets idempotent."""
import argparse
import json
import os
from pathlib import Path


def should_run(folder,pause):
    if pause<0 or pause>16000:
        raise ValueError('Pause must be in the stream')
    tip=folder/'tip.json'
    if not tip.exists():
        if any(folder.glob('restart-*.pt')) or any(folder.glob('stage-*.pt')) or (folder/'complete.json').exists():
            raise ValueError('Found model files without the matching checkpoint tip')
        return True
    return pause in (0,16000) or int(json.loads(tip.read_text())['g'])<pause


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('host',choices=['lora','inflora'])
    cli.add_argument('mode',choices=['adam','loop','global','sample','penalty'])
    cli.add_argument('--pause',type=int,default=0)
    args=cli.parse_args()
    root=Path(os.environ['LOOP_ADAM_ROOT'])/(args.host+'-'+args.mode)
    print('run' if should_run(root,args.pause) else 'done')

"""Fingerprint runtime inputs outside the experiment's own training files."""
import argparse
from importlib.metadata import version
from pathlib import Path
import platform
import os
from experiments.ouro_crg_full_sft.common import read, write, sha
from .protocol import DOC, HERE, REPO, TAGS, check, root, settings


def dependency_record(tag):
    model, bench, _, depth = settings(tag)
    files = [*sorted((REPO/'looplora').glob('*.py')), *sorted(DOC.glob('*.csv'))]
    files += [HERE / f'{name}.py' for name in ('__init__','protocol','engine','train','preflight')]
    for directory, modules in (
        ('ouro_crg_full_sft', ('common','model','decode','extension/trace_runtime','extension/trace_data')),
        ('ouro_peft_order',('train','replay','protocol')),
        ('ouro_peft_scaling',('protocol','stable')),
        ('ouro_e1_order',('protocol',))):
        files.extend(HERE.parent/directory/(m+'.py') for m in modules)
    files += [HERE.parent/('trace-order1-seed11/trace-manifest.json' if bench=='trace' else
                           'crg-algorithmic-seed11/data-manifest.json')]
    files += [HERE.parent/'mixed-lora-seed11'/part/(tag+'.json') for part in ('report','logs/lengths')]
    versions = {name:version(name) for name in ('torch','transformers','triton','huggingface-hub','tokenizers',
                                                'safetensors','rouge','sacrebleu')}
    extras = {}
    if model == 'ouro':
        files.extend(HERE/(m+'.py') for m in ('ouro','precision','decode'))
        snapshot = Path(os.environ['LOOPLORA_OURO_SNAPSHOT'])
    else:
        from .inkling_recipe import GENERATION, MODULES, verify_pilots, checks, transformers_sources
        verify_pilots(tag)
        versions['accelerate'] = version('accelerate')
        files.extend(HERE/(m+'.py') for m in (*MODULES, *GENERATION))
        extras = dict(checks=checks(tag), transformers_sources=transformers_sources())
        files.extend(HERE.parent/'trace-native-ce-seed11'/(m+'.py')
                     for m in ('inkling_storage','packed_experts'))
        snapshot = Path(os.environ['INKLING_SNAPSHOT'])
    proofs = root()/'preflight'/tag
    return dict(**extras,tag=tag,depth=depth,python=platform.python_version(),versions=versions,
                sources={f.relative_to(REPO).as_posix():sha(f) for f in files},
                preflight={f.name:sha(f) for f in sorted(proofs.glob("*.json"))},
                snapshot={f.relative_to(snapshot).as_posix():sha(f) for f in sorted(snapshot.rglob('*'))
                          if f.suffix in ('.json','.txt','.model','.py','.safetensors')})


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('tag',choices=TAGS)
    args=cli.parse_args()
    dest=root()/'identity'/f'{args.tag}.json'
    value=dependency_record(args.tag)
    if dest.exists():
        check(read(dest)==value,"Dependency drift")
    else:
        write(dest,value)
    print(args.tag,len(value['sources']),sha(dest))

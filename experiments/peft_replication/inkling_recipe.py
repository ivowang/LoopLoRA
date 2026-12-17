"""Keep native pilots, the training entry point and the audited manifests together."""
from importlib.util import find_spec
from pathlib import Path
from experiments.ouro_crg_full_sft.common import read, sha, write
from .protocol import HERE, TAGS, check, root

MODULES = ('train', 'engine', 'protocol', 'inkling', 'inkling_recipe')
PILOT_SOURCES = (*MODULES, 'preflight')
GENERATION = ('decode', 'inkling_decode', 'inkling_inputs', 'inkling_evidence')


def code_id(tag):
    check(tag in TAGS[1:], "Expected an Inkling task suite")
    return {name: sha(HERE/f'{name}.py') for name in MODULES}


def transformers_sources():
    lib = Path(find_spec('transformers').origin).parent
    originals = ('models/inkling2_loop/modeling_inkling2_loop.py', 'integrations/moe.py',
                 'generation/utils.py', 'generation/configuration_utils.py')
    return {n: sha(lib/n) for n in originals}


def recipe(tag):
    return dict(entry='experiments.peft_replication.inkling', code=code_id(tag),
                preflight=sha(HERE/'preflight.py'), transformers_sources=transformers_sources(),
                experts='grouped_mm', attention='eager',
                gate='transformers', relative_bias='transformers', calibration='shared_fisher',
                vocab_offload=tag == 'inkling-trace', depth=3, eos=199999, pad=199998)


def record_pilot(tag, method, path, data):
    check(path == root()/'preflight'/tag/(method+'.json') and data['method'] == method
          and data['tag'] == tag and data['restart_identical'] and data['merge_identical'],
          "Invalid native preflight")
    write(path, dict(data, recipe=recipe(tag)))


def verify_pilots(tag):
    binding = recipe(tag)
    paths = [root()/'preflight'/tag/(method+'.json') for method in ('mixed','cl')]
    pilots = [read(f) for f in paths]
    for p, method in zip(pilots, ('mixed','cl'), strict=True):
        check(p.get('recipe') == binding and p['tag'] == tag and p['method'] == method and
              p['restart_identical'] and p['merge_identical'] and p['stage'] == (1 if method == 'mixed' else 2),
              "Run both native Inkling preflights with the dedicated entry point")
    check(pilots[0]['initial'] == pilots[1]['initial'], "Unmatched pilot initialization")
    return {p.name: sha(p) for p in paths}


def checks(tag):
    files = (root()/'diagnostics'/tag/'prefill.json', root()/'diagnostics'/'inkling'/'softcap.json')
    shape, stage = map(read, files)
    check(shape['stress'] and all(x['tag'] == tag and x['peak'] > 0 and len(x['lengths']) == x['cost']['batch']
                                  for x in shape['stress']), "Unverified native generation stress test")
    check(stage['native']['sha256'] == stage['staged']['sha256'] and
          (stage['rows'],stage['width']) == (1682,200058), "Unverified softcap staging")
    return {p.name:sha(p) for p in files}


def verify_run(tag):
    identity = read(root()/'identity'/f'{tag}.json')
    check(identity['tag'] == tag and identity.get('checks') == checks(tag)
          and identity['preflight'] == verify_pilots(tag), "Missing or stale Inkling preflight record")
    check(identity['transformers_sources'] == transformers_sources(), "Changed Transformers installation")
    for module in (*PILOT_SOURCES, *GENERATION):
        f = HERE/f'{module}.py'
        check(sha(f) == identity['sources'][f'experiments/peft_replication/{module}.py'],
              f"Native dependency changed: {module}")

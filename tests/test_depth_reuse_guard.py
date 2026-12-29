import json
import pytest
from experiments.depth_reuse.guard import protect
from experiments.lgr.tracking import digest


def test_done_log_not_truncated(tmp_path):
    file=tmp_path/'events.jsonl'
    rows=[dict(g=i+1) for i in range(2)]
    file.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    sig=digest(dict(total_steps=2))
    (tmp_path/'manifest.json').write_text(json.dumps(dict(total_steps=2)))
    (tmp_path/'complete.json').write_text(json.dumps(dict(signature=sig,g=2,records=digest(rows))))
    tape=file.read_bytes()
    with pytest.raises(ValueError):protect(tmp_path)
    (tmp_path/'tip.json').write_text(json.dumps(dict(signature=sig,g=1)))
    with pytest.raises(ValueError):protect(tmp_path)
    assert tape==file.read_bytes()
    (tmp_path/'tip.json').write_text(json.dumps(dict(signature=sig,g=2)))
    protect(tmp_path)
    file.write_text('{"g":1}\n')
    with pytest.raises(ValueError):protect(tmp_path)


def test_launcher_refuses_cross_protocol(tmp_path,monkeypatch):
    from experiments.depth_reuse.guard import protocol_guard
    root=tmp_path/'cohort-packed-101'
    protocol_guard(root,'packed','ouro-trace','ours')
    protocol_guard(root,'reference','ouro-trace','mixed-packed')
    with pytest.raises(ValueError): protocol_guard(root,'train','ouro-trace','ours')
    with pytest.raises(ValueError): protocol_guard(root,'reference','ouro-trace','mixed')
    with pytest.raises(ValueError): protocol_guard(tmp_path/'native','packed','ouro-trace','inflora')
    with pytest.raises(ValueError): protocol_guard(root,'packed','ouro-crg','inflora')


def test_launch_cpu_binding_is_explicit_and_does_not_change_gpu_or_module(tmp_path):
    import os,subprocess
    from pathlib import Path
    cmd=tmp_path/'taskset'
    cmd.write_text('#!/bin/bash\necho "$CUDA_VISIBLE_DEVICES" "$@"\n')
    cmd.chmod(0o755)
    env=dict(os.environ,PATH=str(tmp_path)+':'+os.environ['PATH'],HOME=str(tmp_path),
             LOOPLORA_DATA=str(tmp_path),LOOP_ADAM_TRAIN_PY='/bin/true')
    run=Path(__file__).resolve().parents[1]/'experiments/depth_reuse/run.sh'
    for gpu,cpus in enumerate(['35-37,111-113','72-75,148-151','29-31,105-107','32-34,108-110']):
        for override in ('','2,4,6'):
            row=subprocess.check_output(['bash',str(run),str(gpu),'train','ouro-crg','tied'],
                  env=dict(env,DEPTH_REUSE_CPUS=override),text=True).split()
            assert row[:4]==[str(gpu),'-c',override or cpus,'/bin/true']
            assert row[-3:]==['experiments.depth_reuse.train','ouro-crg','tied']

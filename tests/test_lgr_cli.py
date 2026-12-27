from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
import unittest


class TestLauncher(unittest.TestCase):
    def test_cpu_helpers_do_not_request_a_gpu_or_an_existing_local_env(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            script = folder / 'helper'
            script.write_text('#!/usr/bin/env bash\nset -u\nprintf "[%s] %s" "$CUDA_VISIBLE_DEVICES" "$*"\n')
            script.chmod(0o755)
            env=dict(os.environ,HOME=tmp,LGR_TRAIN_PY=str(script),LGR_SWAN_PY=str(script))
            def launch(*args):
                return subprocess.run(['bash','experiments/lgr/run.sh',*args],capture_output=True,text=True,env=env,
                                      cwd=Path(__file__).resolve().parents[1])
            for args in [('audit','control','256000','mixed'),('tracking','fork','loop','256000','--verify'),
                         ('finite','--retain'),('finite_report','--archive'),('outcomes','fork','--verify'),
                         ('protection_report',),('revisit','--archive'),('trajectory_report','--archive'),
                         ('coverage_report',),('geometry',)]:
                out = launch('cpu',*args)
                self.assertEqual(out.returncode,0)
                self.assertEqual(out.stdout,'[] -u -m experiments.lgr.'+' '.join(args))
            for args in [('cpu','train'),('cpu','evaluate'),('cpu','finite'),('4','train'),('cpu','other'),
                         ('cpu','protection'),('cpu','trajectory'),('cpu','coverage'),('cpu','stream_memory'),
                         ('cpu','cache_layout')]:
                self.assertNotEqual(launch(*args).returncode,0)
            self.assertFalse((folder/'.cache').exists())

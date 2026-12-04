import sys

import pytest

from looplora.baseline_runner import Job, schedule


def command_job(tmp_path, name, script, *arguments, ready=None):
    command = (sys.executable, "-c", script, *(str(arg) for arg in arguments))
    return Job(name, command, tmp_path / f"{name}.log", ready=ready)


def test_ready_evaluation_uses_a_spare_gpu_during_training(tmp_path):
    checkpoint = tmp_path / "stage-1.pt"
    finished_evaluation = tmp_path / "evaluated"
    second_training_gpu = tmp_path / "training-gpu"
    train = command_job(
        tmp_path, "train", """
from pathlib import Path
import os, sys, time
checkpoint, evaluated = map(Path, sys.argv[1:])
temporary = checkpoint.with_suffix('.tmp')
temporary.write_text(os.environ['CUDA_VISIBLE_DEVICES'])
temporary.replace(checkpoint)
deadline = time.monotonic() + 5
while not evaluated.exists():
    if time.monotonic() >= deadline:
        raise RuntimeError('Training waited too long for concurrent evaluation.')
    time.sleep(0.01)
""", checkpoint, finished_evaluation,
    )
    second = command_job(
        tmp_path, "second", """
from pathlib import Path
import os, sys, time
gpu, evaluated = map(Path, sys.argv[1:])
gpu.write_text(os.environ['CUDA_VISIBLE_DEVICES'])
deadline = time.monotonic() + 5
while not evaluated.exists():
    if time.monotonic() >= deadline:
        raise RuntimeError('Training waited too long for concurrent evaluation.')
    time.sleep(0.01)
""", second_training_gpu, finished_evaluation,
    )
    evaluate = command_job(
        tmp_path, "evaluate", """
from pathlib import Path
import os, sys
checkpoint, evaluated = map(Path, sys.argv[1:])
assert checkpoint.is_file()
evaluated.write_text(os.environ['CUDA_VISIBLE_DEVICES'])
""", checkpoint, finished_evaluation, ready=checkpoint,
    )

    schedule((0, 1, 2, 3), [train, second], [evaluate], poll_seconds=0.01)

    assert checkpoint.read_text() == "0"
    assert second_training_gpu.read_text() == "1"
    assert finished_evaluation.read_text() == "2"


def test_scheduler_reports_a_checkpoint_never_written_by_training(tmp_path):
    train = command_job(tmp_path, "train", "")
    evaluate = command_job(tmp_path, "evaluate", "raise AssertionError()", ready=tmp_path / "stage-1.pt")

    with pytest.raises(RuntimeError, match="stage-1.pt"):
        schedule((0, 1), [train], [evaluate], poll_seconds=0.01)

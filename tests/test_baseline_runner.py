import signal
import sys

import pytest

from looplora import baseline_runner
from looplora.baseline_runner import Job, schedule


def command_job(tmp_path, name, script, *arguments, ready=None):
    command = (sys.executable, "-c", script, *(str(arg) for arg in arguments))
    return Job(name, command, tmp_path / f"{name}.log", ready=ready)


@pytest.mark.parametrize("gpus", [(3, 0, 2, 1), (3,)])
def test_single_config_cli_schedules_ready_evaluations(tmp_path, monkeypatch, gpus):
    config = tmp_path / "lora.json"
    checkpoint = tmp_path / "stage-1.pt"
    final_marker = tmp_path / "finalized"
    evaluation_gpus = gpus[1:] or gpus
    markers = [tmp_path / f"evaluation-{i}" for i in range(len(evaluation_gpus))]
    trainer = command_job(
        tmp_path, "train", """
from pathlib import Path
import os, sys, time
checkpoint, *evaluated = map(Path, sys.argv[1:])
temporary = checkpoint.with_suffix('.tmp')
temporary.write_text(os.environ['CUDA_VISIBLE_DEVICES'])
temporary.replace(checkpoint)
deadline = time.monotonic() + 10
while not all(path.is_file() for path in evaluated):
    if time.monotonic() >= deadline:
        raise RuntimeError('Training waited too long for concurrent evaluation.')
    time.sleep(0.01)
""", checkpoint, *markers[:len(gpus) - 1],
    )
    evaluations = [command_job(
        tmp_path, marker.name, """
from pathlib import Path
import os, sys
checkpoint, evaluated = map(Path, sys.argv[1:])
assert checkpoint.read_text() == '3'
evaluated.write_text(os.environ['CUDA_VISIBLE_DEVICES'])
""", checkpoint, marker, ready=checkpoint,
    ) for marker in markers]
    finalizer = command_job(
        tmp_path, "finalize", """
from pathlib import Path
import os, sys
finalized, *evaluated = map(Path, sys.argv[1:])
assert all(path.is_file() for path in evaluated)
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
finalized.touch()
""", final_marker, *markers,
    )

    def experiment_jobs(paths):
        assert paths == [config]
        return [trainer], evaluations, [finalizer]

    monkeypatch.setattr(sys, "argv", ["baseline_runner", "--config", str(config), "--gpus", *map(str, gpus)])
    monkeypatch.setattr(baseline_runner, "experiment_jobs", experiment_jobs)
    monkeypatch.setattr(baseline_runner, "check_free", lambda _: None)
    monkeypatch.setattr(baseline_runner, "schedule",
                        lambda *args: schedule(*args, poll_seconds=0.01))
    handler = signal.getsignal(signal.SIGTERM)
    try:
        assert baseline_runner.main() == 0
    finally:
        signal.signal(signal.SIGTERM, handler)

    assert checkpoint.read_text() == str(gpus[0])
    assert [path.read_text() for path in markers] == list(map(str, evaluation_gpus))
    assert final_marker.is_file()


def test_cli_rejects_too_many_configs_across_repeated_options(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["baseline_runner", "--config", "a.json", "b.json", "--config", "c.json"])

    with pytest.raises(SystemExit) as error:
        baseline_runner.main()

    assert error.value.code == 2
    assert "Choose one or two JSON configuration files." in capsys.readouterr().err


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


def test_scheduler_rejects_excess_trainers_before_starting_any(tmp_path):
    trainers = [command_job(tmp_path, f"train-{i}", "") for i in range(3)]

    with pytest.raises(ValueError, match="Each training job needs a GPU"):
        schedule((0, 1), trainers, [], poll_seconds=0.01)

    assert not list(tmp_path.iterdir())

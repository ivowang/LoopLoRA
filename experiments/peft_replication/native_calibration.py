"""Read-only replay of an original SDPA Ouro calibration using its native loader."""
from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from experiments.ouro_crg_full_sft.common import sha, write
from . import calibration_replay, engine, ouro_native
from .protocol import ARMS, check


def replay(arm, stage, *, archived=False):
    check(arm in ARMS[1:] and 1 <= stage <= 8, "Invalid native Ouro boundary")
    identity = ouro_native.verify(archived=archived, full=True)
    tag = ouro_native.TAG
    backend = ouro_native.native_backend(tag)

    def load(request):
        check(request == tag, "Unexpected replay model")
        return backend

    def store(path, report):
        check(report["tag"] == tag and report["arm"] == arm and report["stage"] == stage and
              report["matrices"] == 48 and report["exact"] is True and
              report["code"] == sha(Path(calibration_replay.__file__)), "Wrong native replay source")
        report.update(loader=report["code"], code=sha(Path(__file__)), identity=identity)
        write(path, report)

    # Keep the existing capture and equality checks byte-for-byte unchanged.
    # Select the native constructor before any adapter is attached to the model.
    with ExitStack() as stack:
        stack.enter_context(patch.object(engine, "initialize", load))
        stack.enter_context(patch.object(engine, "Engine", ouro_native.NativeOuro))
        stack.enter_context(patch.object(calibration_replay, "write", store))
        calibration_replay.replay(arm, stage)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("arm", choices=ARMS[1:])
    cli.add_argument("stage", type=int, choices=range(1,9))
    cli.add_argument("--archived", action="store_true")
    args = cli.parse_args()
    replay(args.arm, args.stage, archived=args.archived)

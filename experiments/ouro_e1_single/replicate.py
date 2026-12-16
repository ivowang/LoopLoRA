"""Reproduce the paired experiment with one trainer each on 4/5 and two workers on 6/7."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys

from experiments.ouro_e1_order.replicate import device, launch
from .protocol import ARMS, require, root, store

PACKAGE = __package__


def group(arm, logs):
    # Each subprocess has its own CUDA allocator and loads the model afresh.
    for component, extra, label in (("train", [arm], arm), ("replay", [arm], f"replay-{arm}"),
                                    ("evaluate", [], "eval4" if arm == "seq" else "eval5")):
        with (logs/f"{label}.log").open("a") as stream:
            subprocess.run([sys.executable, "-B", "-u", "-m", f"{PACKAGE}.{component}", *extra],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight", "run", *ARMS))
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    work = args.work.resolve()
    logs = work/"logs"
    if args.action in ARMS:  # Child of launch, with exactly one authorized card.
        gpu = 4 if args.action == "seq" else 5
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == device(gpu), "Training device")
        group(args.action, logs)
        return
    os.environ.update(CUDA_VISIBLE_DEVICES="", CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1",
                      USE_HUB_KERNELS="NO", TORCH_DISABLE_NATIVE_JIT="1", PYTHONDONTWRITEBYTECODE="1",
                      PYTORCH_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="3",
                      MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1", OMP_WAIT_POLICY="passive",
                      TOKENIZERS_PARALLELISM="false")
    for key, suffix in (("E1_INPUT_ROOT", "inputs"), ("SINGLE_RUN", "run"),
                        ("SINGLE_QUEUE", "queue"), ("SINGLE_STORE", "models")):
        path = Path(os.environ.setdefault(key, str(work/suffix))).resolve()
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    if args.action == "preflight":
        # Discard the probe weights. The parent order check covers all batches,
        # including the exact subset used here. No parent trainer is launched.
        os.environ.update(E1_RUN=str(root()), E1_STORE=str(store()),
                          E1_SNAPSHOTS=os.environ["SINGLE_QUEUE"])
        subprocess.run([sys.executable, "-B", "-m", "experiments.ouro_e1_order.replicate",
                        "preflight", work], check=True)
    subprocess.run([sys.executable, "-B", "-m", f"{PACKAGE}.protocol"], check=True)
    if args.action == "run":
        launch({4: ("pipeline4", f"{PACKAGE}.replicate", "seq", work),
                5: ("pipeline5", f"{PACKAGE}.replicate", "mix", work),
                6: ("eval6", f"{PACKAGE}.evaluate"),
                7: ("eval7", f"{PACKAGE}.evaluate")}, logs)


if __name__ == "__main__":
    main()

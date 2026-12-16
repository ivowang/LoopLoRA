"""Run the ten-budget study from scratch or extend a verified copy of the first eight."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.ouro_crg_full_sft.common import read
from experiments.ouro_e1_order.replicate import launch
from .prefix import check_initial, is_initial
from .protocol import ARMS, CONFIG, HERE, require

MOD = "experiments.ouro_peft_scaling"
QUEUES = {4: ("mixed",), 5: ("cl512",), 6: ("cl256", "cl016", "cl002"),
          7: ("cl128", "cl064", "cl032", "cl008", "cl004", "cl001")}
EXTENSION = {4: ("mixed",), 5: ("cl512",), 6: ("cl256",)}


def cpu(name, *args):
    subprocess.run([sys.executable, "-B", "-m", name, *args], check=True)


def train_queue(gpu, arms, logs, extended=False):
    for arm in arms:
        module = ".train" if arm == "mixed" else ".stable"
        name = "continued" if extended and arm == "mixed" else arm
        launch({gpu: (name, MOD+module, arm)}, logs)


def extends_initial(work):
    first = work/"run"/"train"/"mixed"/"manifest.json"
    if first.is_file() and is_initial(read(first)):
        check_initial(work/"run", work/"logs")
        return True
    return False


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--phase", default="all",
                     choices=("check", "train", "evaluate", "replay", "audit", "all"))
    args = cli.parse_args()
    work = args.work.resolve()
    require(not work.is_relative_to(HERE), "Keep outputs separate from published results")
    require("LOOPLORA_OURO_SNAPSHOT" in os.environ, "Set LOOPLORA_OURO_SNAPSHOT")
    work.mkdir(parents=True, exist_ok=True)
    logs = work/"logs"
    os.environ.update(CUDA_VISIBLE_DEVICES="", CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1",
                      USE_HUB_KERNELS="NO", TORCH_DISABLE_NATIVE_JIT="1", PYTHONDONTWRITEBYTECODE="1",
                      TOKENIZERS_PARALLELISM="false", PYTORCH_ALLOC_CONF="expandable_segments:True",
                      OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1",
                      OMP_WAIT_POLICY="passive", CUBLAS_WORKSPACE_CONFIG=CONFIG["cublas_workspace"],
                      SCALE_STORE=str(work/"models"), SCALE_RUN=str(work/"run"))
    inputs = Path(os.environ.setdefault("E1_INPUT_ROOT", str(work/"inputs")))
    extended = extends_initial(work)
    if args.phase in ("check", "all"):
        if not (inputs/"crg").is_dir():
            cpu("experiments.ouro_crg_full_sft.inputs", inputs, "--data-only")
        cpu(MOD+".protocol")
        cpu(MOD+".budget")
        cpu("unittest", MOD+".test_protocol", MOD+".test_report", MOD+".test_stable",
            "experiments.ouro_peft_order.test_engine")
    if args.phase in ("train", "all"):
        require(sorted(a for queue in QUEUES.values() for a in queue) == sorted(ARMS), "Incomplete queue")
        queues = EXTENSION if extended else QUEUES
        with ThreadPoolExecutor(max_workers=4) as executor:
            runs = [executor.submit(train_queue, g, arms, logs, extended) for g, arms in queues.items()]
            if extended and not (work/"run"/"continuity.json").exists():
                runs.append(executor.submit(launch, {7: ("continuity", MOD+".continuity")}, work/"qa"))
            for future in runs:
                future.result()
    for phase in ("evaluate", "replay"):
        if args.phase in (phase, "all"):
            extra = ["--replay"] if phase == "replay" else []
            stamp = time.time_ns()
            launch({g: (f"{phase}-{stamp}-{g}", MOD+".evaluate", *extra) for g in QUEUES}, logs)
    if args.phase in ("audit", "all"):
        cpu(MOD+".weights")
        cpu(MOD+".release", "build", "--dest", work/"report")
        cpu(MOD+".viewer", work/"report", work/"curves.html")


if __name__ == "__main__":
    main()

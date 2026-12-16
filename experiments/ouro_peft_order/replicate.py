"""Run the six-way comparison in an isolated directory, using physical GPUs 4–7."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys

from experiments.ouro_e1_order.replicate import launch
from .protocol import REPO, require

MOD = "experiments.ouro_peft_order"
E1 = "experiments.ouro_e1_order"


def cpu(module, *args):
    subprocess.run([sys.executable, "-B", "-m", module, *args], check=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--phase", choices=("check", "train", "evaluate", "replay", "audit", "all"),
                     default="all")
    args = cli.parse_args()
    root = args.work.resolve()
    require(not root.is_relative_to(REPO), "Use an experiment directory outside the source tree")
    require("LOOPLORA_OURO_SNAPSHOT" in os.environ, "Set LOOPLORA_OURO_SNAPSHOT")
    root.mkdir(parents=True, exist_ok=True)
    logs = root/"logs"
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                      USE_HUB_KERNELS="NO", TORCH_DISABLE_NATIVE_JIT="1", PYTHONDONTWRITEBYTECODE="1",
                      PYTORCH_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="3",
                      MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1", OMP_WAIT_POLICY="passive",
                      TOKENIZERS_PARALLELISM="false", PEFT_RUN=str(root/"run"),
                      PEFT_STORE=str(root/"models"))
    inputs = Path(os.environ.setdefault("E1_INPUT_ROOT", str(root/"inputs")))
    if args.phase in ("check", "all"):
        if not (inputs/"crg").is_dir():
            cpu("experiments.ouro_crg_full_sft.inputs", inputs, "--data-only")
        cpu(f"{MOD}.protocol")
        cpu(f"{E1}.reconstruct", "--out", root/"run/rebuild.json")
        cpu("unittest", f"{MOD}.test_engine", f"{MOD}.test_records")
    if args.phase in ("train", "all"):
        # Separate waves also work on a machine without headroom for a decoder
        # running beside a trainer. Each GPU sees the same arm as in the study.
        for wave in ({4: "s3", 5: "o3", 6: "m3", 7: "o1"}, {4: "s1", 7: "m1"}):
            launch({g: (a, f"{MOD}.train", a) for g, a in wave.items()}, logs)
    if args.phase in ("evaluate", "all"):
        launch({g: (f"eval{g}", f"{MOD}.evaluate", "--available") for g in (4, 5, 6, 7)}, logs)
    if args.phase in ("replay", "all"):
        replay = {4: ("s1", "m3"), 5: ("o1", "m1"), 6: ("s3",), 7: ("o3",)}
        launch({g: (f"replay{g}", f"{MOD}.replay", *arms) for g, arms in replay.items()}, logs)
    if args.phase in ("audit", "all"):
        cpu(f"{MOD}.weights")
        cpu(f"{MOD}.audit", "--out", root/"audit.json")


if __name__ == "__main__":
    main()

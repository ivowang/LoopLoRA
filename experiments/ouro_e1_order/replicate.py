"""Launch E1 preflights or the two trainers and evaluators on GPUs 4 to 7."""

from argparse import ArgumentParser
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import time

from .protocol import require

E1 = "experiments.ouro_e1_order"
SFT = "experiments.ouro_crg_full_sft"


def device(index):
    uuid = subprocess.check_output(
        ["nvidia-smi", f"--id={index}", "--query-gpu=uuid", "--format=csv,noheader"],
        text=True).strip()
    require(uuid.startswith("GPU-") and len(uuid.splitlines()) == 1, f"GPU {index}")
    return uuid


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def launch(commands, logs):
    logs.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        running = {}
        for gpu, (label, module, *args) in commands.items():
            path = logs/f"{label}.log"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device(gpu))
            output = stack.enter_context(path.open("a"))
            process = subprocess.Popen([sys.executable, "-B", "-u", "-m", module, *args],
                                       stdout=output, stderr=subprocess.STDOUT, env=env)
            stack.callback(stop, process)
            print(f"GPU {gpu}  {label}  {path}", flush=True)
            running[process] = path
        while running:
            for proc, path in list(running.items()):
                ret = proc.poll()
                if ret is not None:
                    require(ret == 0, f"Child exited with status {ret}. See {path}")
                    del running[proc]
            if running:
                time.sleep(2)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight", "run"))
    cli.add_argument("work", type=Path, help="An isolated directory outside the repository")
    args = cli.parse_args()
    root = args.work.resolve()
    require("LOOPLORA_OURO_SNAPSHOT" in os.environ, "Set LOOPLORA_OURO_SNAPSHOT")
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                      USE_HUB_KERNELS="NO", TORCH_DISABLE_NATIVE_JIT="1", PYTHONDONTWRITEBYTECODE="1",
                      PYTORCH_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="3",
                      MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1", OMP_WAIT_POLICY="passive",
                      TOKENIZERS_PARALLELISM="false")
    root.mkdir(parents=True, exist_ok=True)
    for key, directory in (("E1_INPUT_ROOT", "inputs"), ("E1_STORE", "models"),
                           ("E1_SNAPSHOTS", "queue"), ("E1_RUN", "run")):
        value = Path(os.environ.setdefault(key, str(root/directory))).resolve()
        value.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(value)
    inputs = Path(os.environ["E1_INPUT_ROOT"])
    store = Path(os.environ["E1_STORE"])
    if not (inputs/"crg").exists():
        subprocess.run([sys.executable, "-B", "-m", f"{SFT}.inputs", inputs, "--data-only"],
                       check=True)
    subprocess.run([sys.executable, "-B", "-m", f"{E1}.protocol"], check=True)
    if args.action == "preflight":
        # Reuse just the data, never write into the source dataset directory.
        folder = root/"checks"
        folder.mkdir(exist_ok=True)
        if not (folder/"crg").exists():
            (folder/"crg").symlink_to(inputs/"crg", target_is_directory=True)
        require((folder/"crg").samefile(inputs/"crg"), "Unrelated preflight inputs")
        subprocess.run([sys.executable, "-B", "-m", f"{E1}.reconstruct", "--out",
                        folder/"batches.json"], check=True)
        launch({4: ("readout", f"{SFT}.check", folder, "4"),
                5: ("gradient", f"{SFT}.verify_gradients", folder, "4", "--scratch", store),
                6: ("greedy", f"{SFT}.parity", folder, "4"),
                7: ("resume", f"{E1}.recovery", store, folder/"restore.json")}, root/"logs")
    else:
        launch({4: ("seq", f"{E1}.train", "seq"),
                5: ("mix", f"{E1}.train", "mix"),
                6: ("eval6", f"{E1}.evaluate"),
                7: ("eval7", f"{E1}.evaluate")}, root/"logs")


if __name__ == "__main__":
    main()

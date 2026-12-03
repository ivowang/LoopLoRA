"""Run independent experiment configurations on a fixed set of GPU slots."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", required=True, type=Path)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--wait-free", action="store_true",
                        help="Wait for each physical card's memory use to drop below 256 MiB.")
    args = parser.parse_args()
    gpus = [int(x) for x in args.gpus.split(",")]
    if not gpus or len(gpus) != len(set(gpus)) or not set(gpus).issubset({0, 1, 2, 3}):
        parser.error("Choose distinct physical GPU indices from 0,1,2,3.")
    configs = sorted(args.config_dir.glob("*.json"))
    if not configs:
        parser.error("No experiment configurations were found.")
    paths = [Path(json.loads(path.read_text(encoding="utf-8"))["run_dir"]).resolve() for path in configs]
    if len(paths) != len(set(paths)):
        parser.error("Every configuration needs a distinct run directory.")

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    pending = deque(zip(configs, paths, strict=True))
    active = {}
    failures = 0
    with ExitStack() as cleanup:
        try:
            while pending or active:
                for index, (process, path, log) in list(active.items()):
                    status = process.poll()
                    if status is None:
                        continue
                    failures += int(status != 0)
                    print(f"GPU {index} finished {path.name}, exit {status}.", flush=True)
                    log.close()
                    del active[index]
                idle = set(gpus)
                if args.wait_free and pending:
                    query = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used",
                                                     "--format=csv,noheader,nounits"], text=True)
                    idle = {index for index, used in (map(int, line.split(",")) for line in query.splitlines())
                            if used < 256}
                for index in gpus:
                    if index in active or index not in idle or not pending:
                        continue
                    config, path = pending.popleft()
                    path.mkdir(parents=True, exist_ok=True)
                    log = cleanup.enter_context((path / "worker.log").open("a", encoding="utf-8"))
                    log.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} GPU {index}: {config.resolve()}\n")
                    log.flush()
                    env = os.environ | {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(index),
                                       "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
                    env.setdefault("OMP_NUM_THREADS", "2")
                    process = subprocess.Popen([sys.executable, "-m", "looplora.run", "--config", str(config)],
                                               env=env, stdout=log, stderr=subprocess.STDOUT)
                    print(f"GPU {index} started {path.name} (PID {process.pid}).", flush=True)
                    active[index] = (process, path, log)
                if pending or active:
                    time.sleep(3)
        finally:
            for process, _, _ in active.values():
                process.terminate()
            for process, _, _ in active.values():
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())

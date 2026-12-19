"""Report vocabulary shared by numerical programs and the isolated SwanLab environment."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPORT = Path("/data0/ziyi/looplora") / HERE.name / "exports"
GROUPS = ["ouro-trace", "ouro-crg", "inkling-trace", "inkling-crg"]
BASE = "without-fisher"
ARMS = (BASE, "lora", "o-lora", "sd-lora", "inflora", "ours-rank8")
DIRECTIONS = ("own", "activation", "local", "multi-local", "diag", "tied", "joint", "prediction")
HEAD = ("raw", *DIRECTIONS)

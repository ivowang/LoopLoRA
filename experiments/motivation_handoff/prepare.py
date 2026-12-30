"""Export a fresh motivation run on the first four local GPUs, leaving old records intact."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

REF = "b861352f560c14cd3a9341646d3663e24578ef7e"
ROOT = Path(__file__).resolve().parents[2]
STUDY = Path("experiments/inflora_scaling")
EXCLUDE = (
    "evidence", "records", "diagonal/evidence", "diagonal/records",
    "extra/evidence", "extra/records", "extra/recovered.csv",
    "plain/evidence", "plain/records", "preflight/ouro-crg",
    "preflight/ouro-trace", "preflight/inkling-crg", "preflight/inkling-trace",
)


def replace_once(path: Path, old: str, new: str):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"Unexpected source in {path}")
    path.write_text(source.replace(old, new))


def adapt_allocation(study: Path):
    """Change PCI indices and record the new ledger in both dependent source locks."""
    protocol, ledger = study / "protocol.py", study / "ledger.py"
    extra, plain = study / "extra/sources.json", study / "plain/sources.json"
    previous = sha256(ledger.read_bytes()).hexdigest()

    def shared():
        canonical = json.dumps(json.loads(extra.read_bytes()), sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode()).hexdigest()

    previous_shared = shared()
    for path in (protocol, ledger):
        replace_once(path, 'tuple("4567")', 'tuple("0123")')
    replace_once(protocol, "from 4, 5, 6, 7", "from 0, 1, 2, 3")
    test = study / "test_protocol.py"
    replace_once(test, 'for gpu in "4567"', 'for gpu in "0123"')
    replace_once(test, '("","0","3","0,4","4,5","8")', '("","4","7","0,4","0,1","8")')
    replace_once(extra, previous, sha256(ledger.read_bytes()).hexdigest())
    replace_once(plain, previous_shared, shared())


def export(dest: Path):
    """Write only a new private tree. Never patch a checkout or an existing run."""
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    paths = [".", *(f":(exclude){STUDY / item}" for item in EXCLUDE)]
    paths.extend(f":(exclude)docs/motivation/{name}" for name in ("tables", "exposure", "task-count", "figures"))
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "archive", REF, "--", *paths], cwd=ROOT, check=True, stdout=archive)
        archive.seek(0)
        subprocess.run(["tar", "--no-same-owner", "-xf", "-"], cwd=tmp, stdin=archive, check=True)
        adapt_allocation(Path(tmp) / STUDY)
        # Both paths are on the same filesystem. Refuse even an empty concurrent destination.
        subprocess.run(["mv", "-Tn", "--", tmp, dest], check=True)
        if Path(tmp).exists():
            raise FileExistsError(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    export(parser.parse_args().dest)

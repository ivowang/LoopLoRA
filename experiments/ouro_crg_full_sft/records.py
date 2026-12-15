"""Deterministic, weight-free archives for offline replay and optional re-scoring."""

from contextlib import contextmanager
from pathlib import Path
import tempfile
import zipfile

from .audit import audit_seed, require
from .common import (DEPTHS, STAGES, TASKS, atomic, run_dir, stage_file)


def members(seed, depths=DEPTHS):
    yield Path("selection.json")
    for d in depths:
        folder = run_dir(Path(), seed, d)
        yield folder/"config.json"
        for stage in STAGES:
            if stage:
                yield stage_file(folder, stage)
            directory = folder/"eval"/f"{stage:02d}"
            yield directory/"result.json"
            for task in TASKS:
                yield directory/f"{task}.json"
                yield directory/f"{task}.jsonl.gz"


def pack(root, seed, destination, *, depths=DEPTHS):
    with atomic(destination) as temp, zipfile.ZipFile(temp, mode="w") as archive:
        for item in members(seed, depths):
            header = zipfile.ZipInfo(item.as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            header.external_attr = 0o100644 << 16
            header.compress_type = zipfile.ZIP_STORED if item.suffix == ".gz" else zipfile.ZIP_DEFLATED
            archive.writestr(header, (root/item).read_bytes())


@contextmanager
def unpack(path, seed, data=None, *, depths=DEPTHS):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with zipfile.ZipFile(path) as archive:
            allowed = list(members(seed, depths))
            require(archive.namelist() == [x.as_posix() for x in allowed], "Wrong evidence archive layout")
            for item in allowed:
                info = archive.getinfo(item.as_posix())
                require(info.file_size < 4*1024**2, "Oversized member")
                dest = folder/item
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(info))
        if data is not None:
            (folder/"crg").symlink_to((data/"crg").resolve(), target_is_directory=True)
        yield folder


def replay(path, seed, data=None, *, depths=DEPTHS):
    with unpack(path, seed, data, depths=depths) as root:
        return audit_seed(root, seed, rescore=data is not None, depths=depths)

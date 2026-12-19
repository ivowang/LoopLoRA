"""Regression checks for portable evidence, using no model or production paths."""
import gzip
from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from . import records
from .protocol import ARMS, GRID, HERE


@pytest.mark.parametrize("name", [
    "training/inkling-crg/mixed/latest.json",
    "eval/inkling-crg/mixed/1000/primary/ab.json",
    "eval/inkling-crg/mixed/1000/primary/ab.jsonl.gz",
    "eval/inkling-crg/mixed/1000/primary/blocks/ab/0000.json.gz",
])
def test_no_additional_payload(tmp_path, name):
    with ZipFile(HERE/"report"/"inkling-crg"/"records.zip") as z:
        raw = z.read(name)
    path = tmp_path/name.split("/")[-1]
    path.write_bytes(raw)
    records.check_fields("inkling-crg", path)
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    changed = json.loads(raw.splitlines()[0] if name.endswith(".jsonl.gz") else raw)
    changed["prompt"] = "extra"
    data = json.dumps(changed).encode()
    path.write_bytes(gzip.compress(data) if name.endswith(".gz") else data)
    with pytest.raises(ValueError,match="Unexpected fields"):
        records.check_fields("inkling-crg", path)


def test_archive_file_scope_and_generation_receipts():
    folder = HERE/"report"/"inkling-crg"
    with ZipFile(folder/"records.zip") as z:
        names = set(z.namelist())
        assert len(names) == len(z.namelist())
        assert all(p.endswith((".json",".jsonl.gz",".json.gz",".json.sha256")) for p in names)
        assert {p.split("/")[0] for p in names} == {"identity","training","eval"}
        assert {p.split("/")[2] for p in names if p.startswith("training/")} == set(ARMS)
        scores = records.read_table(folder,"scores")
        assert len(scores) == 2*len(GRID)*10
        for row in scores:
            base = "eval/inkling-crg/{arm}/{examples}".format(**row)
            for kind, column in (("primary","predictions"),("replay","replay")):
                prefix = f"{base}/{kind}/{row['task']}"
                meta = json.loads(z.read(prefix+".json"))
                assert meta["source"]["model"] == row["model"]
                assert sha256(z.read(prefix+".jsonl.gz")).hexdigest() == meta["sha256"] == row[column]


def test_partial_training_table_rejected(tmp_path, monkeypatch):
    tag = "inkling-crg"
    monkeypatch.setenv("REP_ROOT",str(tmp_path))
    path = tmp_path/"identity"/f"{tag}.json"
    path.parent.mkdir()
    path.write_bytes((HERE/"preflight"/tag/"dependencies.json").read_bytes())
    (tmp_path/"training.csv").write_text("arm,examples\nmixed,1000\n")
    with pytest.raises(ValueError,match="Incomplete training table"):
        records.endpoints(tag,tmp_path)

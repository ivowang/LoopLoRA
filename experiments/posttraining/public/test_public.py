"""Synthetic input only. No benchmark examples or network access are needed."""

import base64
from hashlib import sha256
import json
import zlib

import pytest

from . import acquire, prepare
from .code import decoded_cases, lcb_row, paired_inputs


def envelope(payload, framed=True, suffix=b""):
    text = json.dumps(payload).encode()
    literal = b"X" + len(text).to_bytes(4, "little") + text + b"\x94." + suffix
    frame = b"\x95" + len(literal).to_bytes(8, "little") if framed else b""
    return base64.b64encode(zlib.compress(b"\x80\x04" + frame + literal)).decode()


@pytest.mark.parametrize("framed", [True, False])
def test_decode_single_inert_string(framed):
    cases = [{"input": "1\n2", "output": "3", "testtype": "functional"}]
    row = {
        "metadata": '{"func_name":"f"}',
        "public_test_cases": "[]",
        "private_test_cases": envelope(cases, framed),
    }
    assert lcb_row(row)["private_test_cases"] == cases
    assert row["metadata"] == {"func_name": "f"}


def test_reject_extra_or_nonliteral_data():
    with pytest.raises(ValueError):
        decoded_cases(envelope([], suffix=b"x"))
    with pytest.raises(ValueError):
        decoded_cases(base64.b64encode(zlib.compress(b"\x80\x04N\x94.")))
    with pytest.raises(ValueError):
        lcb_row(
            {
                "metadata": "{}",
                "public_test_cases": "[]",
                "private_test_cases": envelope([{"input": "", "output": "", "testtype": "functional"}]),
            }
        )


def test_paired_input_values_and_duplicates():
    pair = {"task_id": "Synthetic/1", "base_input": [[1], [3]], "plus_input": [[1]]}
    assert paired_inputs("    inputs = [[3], [1]]", pair) == 2
    with pytest.raises(ValueError):
        paired_inputs("inputs = [[4], [1]]", pair)
    with pytest.raises(ValueError):
        paired_inputs("inputs = get_values()", pair)


def test_failed_source_hash_preserves_existing_file(tmp_path, monkeypatch):
    dest = tmp_path / "sample.bin"
    dest.write_bytes(b"existing")
    item = {"bytes": 3, "sha256": sha256(b"yes").hexdigest(), "url": "https://example.org/test"}
    monkeypatch.setattr(acquire, "request", lambda *a: b"bad")
    with pytest.raises(ValueError):
        acquire.download(item, dest, 1)
    assert dest.read_bytes() == b"existing"
    monkeypatch.setattr(acquire, "request", lambda *a: b"yes")
    acquire.download(item, dest, 1)
    assert dest.read_bytes() == b"yes"


def test_audit_compares_only_raw_primary_field_and_preserves_all_rows(tmp_path):
    suites = {}
    for suite in ("u", "v"):
        path = tmp_path / (suite + ".jsonl")
        path.write_text(json.dumps({"id": suite, "question": "same", "choices": [suite]}) + "\n")
        suites[suite] = {"id_field": "id", "prompt_field": "question", "path": path.name}
    stats = prepare.prompt_audit(tmp_path, suites, {})
    assert (stats["rows"], stats["unique_strings"]) == (2, 1)
    assert len(stats["cross_suite_matches"]) == 1


def test_artifacts_must_match_versioned_hashes(tmp_path):
    f = tmp_path / "heldout.jsonl"
    f.write_bytes(b'{"synthetic":1}\n')
    spec = {
        "path": f.name,
        "bytes": f.stat().st_size,
        "sha256": sha256(f.read_bytes()).hexdigest(),
        "rows": 1,
    }
    manifest = {"suites": {"heldout": spec}, "supplemental": {}}
    prepare.verify_artifacts(tmp_path, manifest)
    f.write_bytes(b'{"synthetic":2}\n')
    with pytest.raises(ValueError):
        prepare.verify_artifacts(tmp_path, manifest)


def test_range_resume_and_order(tmp_path, monkeypatch):
    payload = b"abcdefgh"
    digest = sha256(payload).hexdigest()
    item = {"bytes": len(payload), "sha256": digest, "url": "https://huggingface.co/example"}
    target = tmp_path / "ranges.bin"
    cached = tmp_path / f".{digest}.3.chunk"
    cached.write_bytes(payload[3:6])
    seen = []

    def read_piece(spec, interval):
        assert spec == item
        lo, hi = interval
        seen.append(interval)
        return payload[lo : hi + 1]

    monkeypatch.setattr(acquire, "CHUNK", 3)
    monkeypatch.setattr(acquire, "request", read_piece)
    acquire.download(item, target, 2)
    assert sorted(seen) == [(0, 2), (6, 7)]
    assert target.read_bytes() == payload
    assert not cached.exists()


def test_sources_offline_default_rejects_changed_data(tmp_path, monkeypatch):
    source = tmp_path / "raw.bin"
    source.write_bytes(b"1")
    sample = {"local_path": source.name, "bytes": 1, "sha256": sha256(b"2").hexdigest()}
    monkeypatch.setattr(acquire, "LOCK", {"synthetic": sample})
    monkeypatch.setattr(acquire, "request", lambda *args: pytest.fail("Unexpected HTTP request"))
    with pytest.raises(ValueError):
        acquire.sources(tmp_path)
    source.write_bytes(b"2")
    assert acquire.sources(tmp_path) == {"synthetic": source}


def test_lcb_ids_follow_same_lexical_order_in_both_views(tmp_path):
    from .code import sorted_records

    path = tmp_path / "synthetic.jsonl"
    rows = [{"question_id": key} for key in ("z", "2", "11")]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert [r["question_id"] for r in sorted_records(path)] == ["11", "2", "z"]


def test_byte_ranges_are_relative_to_the_verified_excerpt():
    item = {"bytes": 20, "byte_range": [70, 89], "upstream_bytes": 100}
    assert acquire.remote_range(item, None) == (70, 89, 100)
    assert acquire.remote_range(item, (1, 3)) == (71, 73, 100)
    assert acquire.remote_range({"bytes": 55}, (6, 11)) == (6, 11, 55)
    assert acquire.remote_range({"bytes": 55}, None) is None
    with pytest.raises(ValueError):
        acquire.remote_range(item, (0, 20))


def test_committed_manifest_covers_pinned_sources_and_suites():
    from pathlib import Path
    from .artifacts import COUNT

    canonical = Path(__file__).with_name("manifest.json").read_bytes()
    manifest = json.loads(canonical)
    assert prepare.encode_manifest(manifest) == canonical
    assert manifest["sources"] == acquire.LOCK
    assert {k: v["rows"] for k, v in manifest["suites"].items()} == COUNT
    assert manifest["suite_rows"] == manifest["prompt_audit"]["rows"] == sum(COUNT.values())
    used = {name for r in prepare.records(manifest) for name in r["sources"] + r.get("checks", [])}
    assert used == set(acquire.LOCK)
    assert manifest["supplemental"]["livecodebench_v6_prompts"]["rows"] == COUNT["livecodebench_v6"]


def test_build_passes_source_map_to_all_readers(tmp_path, monkeypatch):
    source_map = {"synthetic": tmp_path / "source.bin"}
    seen = []

    def check(out, sources):
        assert out == tmp_path and sources is source_map
        seen.append(out)
        return {}, {}

    def live(out, sources):
        check(out, sources)
        return {"rows": 2}, {}, {}

    monkeypatch.setattr(prepare, "simple", check)
    monkeypatch.setattr(prepare, "code_suites", check)
    monkeypatch.setattr(prepare, "live", live)
    monkeypatch.setattr(prepare, "prompt_audit", lambda *args: {})
    assert prepare.build(tmp_path, source_map)["suite_rows"] == 2
    assert len(seen) == 3

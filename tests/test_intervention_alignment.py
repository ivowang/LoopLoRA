"""Spectrum weights refer to the source, with truncation and transition averaging kept separate."""

from importlib import import_module

import numpy as np
import pytest


def module():
    return import_module("experiments.loop-interventions-seed11.alignment")


def test_projection_coefficients_compare_input_vectors_in_eigenvalue_order():
    a = module()
    eye = np.eye(4)
    source = np.stack([eye[:, :2], eye[:, :2]])
    other = np.stack([eye[:, [0, 2]], eye[:, [1, 3]]])
    observed = a.components(source, other)
    np.testing.assert_allclose(observed, [[1, 0], [0, 1]])
    np.testing.assert_allclose(a.components(source, -other[:, :, ::-1]), observed)
    np.testing.assert_allclose(a.components(source[:, :, ::-1], other), 1 - observed)
    np.testing.assert_allclose(a.components(source, source), np.ones((2, 2)))
    with pytest.raises(ValueError):
        a.components(source, other[1:])
    with pytest.raises(ValueError):
        a.components(source, 2 * other)


def test_alignment_is_ratio_of_sums_within_switch_and_equals_trace_formula():
    a = module()
    basis = np.eye(4)
    q = np.stack([basis[:, :2], basis[:, :2]])
    r = np.stack([basis[:, [0, 2]], basis[:, [1, 3]]])
    s = np.array([[9.0, 1.0], [2.0, 1.0]])
    total = np.array([11.0, 4.0])
    projected = a.components(q, r)
    z = a.summarize(projected, s, total)
    assert z["plain"] == pytest.approx(0.5)
    assert z["weighted"] == pytest.approx(10 / 13)
    assert z["top_share"] == pytest.approx(13 / 15)
    assert z["covered_over_trace"] == pytest.approx(10 / 15)
    exact = sum(np.trace(y.T @ (x @ np.diag(w) @ x.T) @ y) for x, y, w in zip(q, r, s, strict=True))
    assert z["weighted"] == pytest.approx(exact / s.sum())
    assert z["top_share"] * z["weighted"] == pytest.approx(z["covered_over_trace"])


def test_reject_incompatible_spectra_or_overlaps():
    a = module()
    s = np.array([[9.0, 1.0], [2.0, 1.0]])
    t = np.array([12.0, 4.0])
    p = np.full_like(s, 0.5)
    for invalid in [
        (p, -s, t),
        (p, s[:, ::-1], t),
        (p, s, t - 2),
        (p, s, t[:1]),
        (p, s[:1], t),
        (p * -0.1, s, t),
        (p * 3, s, t),
        (p * np.nan, s, t),
    ]:
        with pytest.raises(ValueError):
            a.summarize(*invalid)


def test_tracking_only_reports_requested_direction_and_both_reference_denominators():
    t = import_module("experiments.loop-interventions-seed11.tracking")
    rows = [
        dict(
            i=2,
            source=x,
            target=y,
            subset=subset,
            weighted=0.85 if x == "joint" else 0.5,
            top_share=0.82 if x == "joint" else 0.67,
        )
        for x in t.design.DIRECTIONS[1:]
        for y in t.design.DIRECTIONS
        for subset in ("q_proj", "v_proj", "all")
    ]
    z = t.alignment_values(2, rows)
    assert len(z) == 10 and z["joint_coverage/tied"] == 0.85 and z["tied_coverage/diag"] == 0.5
    assert z["top_share/tied"] == 0.67 and z["top_share/joint"] == 0.82
    with pytest.raises(ValueError):
        t.alignment_values(1, rows)
    with pytest.raises(ValueError):
        t.alignment_values(
            2, [*rows, next(x for x in rows if x["source"] == "joint" and x["subset"] == "all")]
        )


def test_summary_rejects_permuting_spectra_across_projections_even_at_same_trace(tmp_path):
    from hashlib import sha256
    import json

    a = module()
    folder = tmp_path / "ouro-trace"
    folder.mkdir()
    stats = {"spectrum": [[9.0, 1.0], [2.0, 1.0]], "trace": [12.0, 4.0]}
    original = json.dumps(stats).encode()
    swapped = json.dumps({k: v[::-1] for k, v in stats.items()}).encode()
    (folder / "study.json").write_bytes(swapped)
    meta = dict(study_sha256=sha256(original).hexdigest())
    digest = a.facts.pack(folder / "alignment.npz", meta, {})
    (folder / "alignment.sha256").write_text(digest + "\n")
    with pytest.raises(ValueError, match="spectrum archive"):
        a.summary(folder.name, root=tmp_path, out=tmp_path / "out")

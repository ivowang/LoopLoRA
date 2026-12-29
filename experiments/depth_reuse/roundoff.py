"""Read-only precision check for near-null inputs of the orthogonal supplement.

Keep the signed projected moments and the original observer's fingerprints.
A small negative eigenvalue is accepted only with a backward-error witness
at the scale of the unprojected FP32 moment. No correction is applied.
"""
import argparse
from functools import partial
from unittest.mock import patch

import numpy as np

from experiments.long_training_retention.catalog import require, sha


def _inspect(sig):
    n = sig['shared'] + sig['extra']
    inp, out = [np.asarray(sig[key], dtype=np.float64) for key in ('input', 'output')]
    require(n > 0 and inp.shape == (4, n, n) and out.shape == (n, n),
            'Wrong Gram shape')
    for gram in (inp, out):
        require(np.isfinite(gram).all() and
                np.allclose(gram, gram.swapaxes(-1, -2), atol=1.e-7, rtol=1.e-6),
                'Invalid projected Gram matrix')
    require(np.linalg.eigvalsh(out).min() >= -1.e-6 * np.abs(out).max(),
            'Indefinite output Gram matrix')
    eig = np.linalg.eigvalsh(inp)
    if eig.min() >= -1.e-6 * np.abs(inp).max():
        return None
    require(np.abs(inp - inp.swapaxes(1, 2)).max() <= 1.e-12 * np.abs(inp).max(),
            'Asymmetric moment in backward-error check')
    # The skew part from the double contraction is orthogonal to symmetric
    # corrections. Include it in the distance without rewriting the input.
    sym = .5 * (inp + inp.swapaxes(1, 2))
    neg = np.minimum(np.linalg.eigvalsh(sym), 0.)
    return np.hypot(np.linalg.norm(neg, axis=1), np.linalg.norm(inp - sym, axis=(1, 2)))


def _relative(negative, moment_norm, sigma_min):
    # For G = A H A^T and E = (-G)_+, A^+ E (A^+)^T shifts G by E.
    # Its Frobenius norm is at most ||E||_F / sigma_min(A)^2.
    h, s = [np.asarray(x, dtype=np.float64) for x in (moment_norm, sigma_min)]
    require(all(v.shape == (4,) and np.isfinite(v).all() and np.all(v > 0) for v in (h, s)),
            'Invalid moment or factor scale')
    rel = negative / h / s**2
    require(np.all(rel <= 2.**-24), 'Exceeds FP32 backward-error allowance')
    return rel


def check(sig):
    negative = _inspect(sig)
    if negative is None:
        require('roundoff' not in sig, 'Spurious precision record')
        return
    rec = sig.get('roundoff', {})
    require(set(rec) == {'source', 'moment_norm', 'sigma_min', 'relative'} and
            rec['source'] == sha(__file__), 'Missing or changed precision record')
    rel = _relative(negative, rec['moment_norm'], rec['sigma_min'])
    require(np.shape(rec['relative']) == (4,) and
            np.allclose(rel, rec['relative'], rtol=1.e-7, atol=1.e-15),
            'Inconsistent backward-error bound')


def project(a, b, cov, shared, extra, *, base=None):
    import torch
    if base is None:
        from .response import project as base
    sig = base(a, b, cov, shared, extra)
    negative = _inspect(sig)
    if negative is not None:
        require(cov.dtype == torch.float32, 'Expected stored FP32 moments')
        h = torch.linalg.matrix_norm(cov.double()).tolist()
        s = torch.linalg.svdvals(a.double()).amin(-1).tolist()
        relative = _relative(negative, h, s)
        sig['roundoff'] = dict(source=sha(__file__), moment_norm=h, sigma_min=s,
                               relative=relative.tolist())
    return sig


def values(sig, *, base=None):
    if 'roundoff' not in sig:
        if base is None:
            from .response import values as base
        return base(sig)
    check(sig)
    # Independent of the archived scalar audit. Retain signed cross terms.
    out = np.asarray(sig['output'])
    r = sig['shared']
    rows = []
    for g in np.asarray(sig['input']):
        x = float(np.trace(out[:r, :r] @ g[:r, :r]))
        y = float(np.trace(out[r:, r:] @ g[r:, r:]))
        t = float(np.trace(out @ g))
        require(np.diag(g).min() >= -1.e-8 and min(x, y, t) >= -1.e-9 and
                abs(t-x-y) <= 2*np.sqrt(max(x*y, 0.)) + 1.e-7, 'Invalid response energies')
        rows.append(dict(shared=x, extra=y, joint=t, cross=t-x-y))
    return rows


def observe(tag):
    from . import orthogonal, response
    with (patch.object(response, 'project', partial(project, base=response.project)),
          patch.object(response, 'values', partial(values, base=response.values))):
        orthogonal.run(tag, 'orthogonal', observe=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag', choices=('ouro-crg', 'ouro-trace'))
    observe(**vars(parser.parse_args()))

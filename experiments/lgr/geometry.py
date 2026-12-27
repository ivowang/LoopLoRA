"""Equal-step, equal-progress geometry on the archived stage 8→9 LGR trajectory."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .metrics import require
from .report import HERE, save

RECORD = HERE / "records/256000/trajectory.json.gz"
SOURCE = "7546dbd841c6d1ff1fcd7b351e797c2f13ed52a24fb4f1645cebf444cb67dc87"
TASKS = [
    "base_conversion",
    "binary_alternation",
    "binary_matrix",
    "caesar_cipher",
    "cryptarithm",
    "isomorphic_strings",
    "jugs",
    "rotate_matrix",
]
METHODS = ("same_probes", "leave_one_task_out", "previous_32")
ADAM = np.array([1.0, 0.0, 0.0, 0.0])


def extract(src):
    raw = src.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Use the trajectory archived at 40214d6dc02a")
    steps = json.loads(gzip.decompress(raw))["steps"]
    require(
        [s["g"] for s in steps] == list(range(12801, 14401)), "Stage 9 is incomplete"
    )

    def col(name):
        return np.array([s["game"][name] for s in steps], dtype=np.float64)

    # The archive uses [sum(u), u1, u2, u3, repair]. Exclude the repair
    # direction. The first four columns span u1, u2, u3, u4 exactly.
    G = col("gram")[:, :4, :4]
    gain = col("gain")[:, :4]
    Q = col("quad")[:, :, :4, :4]
    require(
        np.max(abs(G[:, 0, 0] - col("radius") ** 2)) < 1e-10, "Adam radius mismatch"
    )
    require(
        G.shape == (1600, 4, 4)
        and gain.shape == (1600, 4)
        and Q.shape == (1600, 8, 4, 4),
        "Wrong trajectory dimensions",
    )
    require(np.min(np.linalg.eigvalsh(Q)) > -1e-10, "Indefinite response")
    return G, gain, Q


def norm(a):
    return np.linalg.norm(a, axis=-1)


def vec(A, x):
    return (A @ x[..., None])[..., 0]


def tr(A):
    return A.swapaxes(-2, -1)


class Section:
    """Equal-step, equal-progress intersection in orthonormal coordinates."""

    def __init__(self, G, gain):
        self.G, self.gain = G, gain
        self.radius = np.sqrt(G[:, 0, 0])
        self.keep = gain[:, 0] > 0
        # With B the matrix of physical proposals, G=B^T B. B M is an
        # orthonormal frame scaled to the Adam radius and M e1=e1.
        M = np.linalg.inv(tr(np.linalg.cholesky(G))) * self.radius[:, None, None]
        require(np.allclose(M[:, :, 0], ADAM), "Wrong Adam coordinates")
        b = vec(tr(M), gain)
        self.optimum = norm(b)
        dual = self.radius * np.sqrt((gain * vec(np.linalg.inv(G), gain)).sum(1))
        require(
            np.allclose(self.optimum, dual, rtol=1e-10, atol=1e-11),
            "Inconsistent gain bound",
        )
        require(np.all(self.optimum > 0), "Zero projected gradient")
        n = b / self.optimum[:, None]
        self.cos = n[:, 0]
        # F spans the three directions with zero change to the first-order gain.
        v = n + np.where(self.cos >= 0, 1.0, -1.0)[:, None] * ADAM
        v = v / norm(v)[:, None]
        F = (np.eye(4)[None] - 2 * v[:, :, None] * v[:, None, :])[:, :, 1:]
        self.rho = norm(F[:, 0, :])
        self.center = vec(M, self.cos[:, None] * n)
        self.W = (M @ F) * self.rho[:, None, None]
        self.adam_z = F[:, 0, :] / np.maximum(self.rho[:, None], 1e-30)
        self.angle = 2 * np.degrees(np.arctan2(self.rho, self.cos))
        require(
            np.max(abs(self.center + vec(self.W, self.adam_z) - ADAM)) < 1e-9,
            "Adam outside section",
        )
        self.check(2 * self.center - ADAM)
        self.err_gain = 0.0
        self.err_norm = 0.0

    def check(self, a):
        eg = np.max(abs((self.gain * a).sum(1) - self.gain[:, 0]))
        en = np.max(abs(norm(vec(tr(np.linalg.cholesky(self.G)), a)) / self.radius - 1))
        require(eg < 1e-9 and en < 1e-8, "Candidate changed the step norm or gain")
        return float(eg), float(en)

    def solve(self, cost):
        """Globally minimize a^T cost a on a=center+Wz with ||z||=1.

        Solve (H+lambda I)z=-l and certify H+lambda I is PSD. Both
        conditions and feasibility suffice for a global minimum on the sphere.
        Input matrices are per-step, with no old-example repair direction.
        """
        scale = np.maximum(norm(cost.reshape(len(cost), -1)), 1e-90)
        T = cost / scale[:, None, None]
        H = tr(self.W) @ T @ self.W
        ell = vec(tr(self.W), vec(T, self.center))
        val, frame = np.linalg.eigh((H + tr(H)) * 0.5)
        rhs = -vec(tr(frame), ell)
        gap = val - val[:, :1]
        lo = np.zeros(len(val))
        hi = norm(rhs)
        for _ in range(72):
            mid = (lo + hi) * 0.5
            too_big = norm(rhs / np.maximum(gap + mid[:, None], 1e-140)) > 1
            lo = np.where(too_big, mid, lo)
            hi = np.where(too_big, hi, mid)
        z0 = rhs / np.maximum(gap + hi[:, None], 1e-140)
        # Hard case at the lowest eigenvalue.
        hard = norm(z0) < 1 - 1e-9
        z0[hard, 0] = np.sqrt(np.maximum(0.0, 1 - (z0[hard, 1:] ** 2).sum(1)))
        require(
            np.max(norm((gap + hi[:, None]) * z0 - rhs)) < 1e-8,
            "Stationarity check failed",
        )
        require(np.min(gap + hi[:, None]) >= -1e-12, "Indefinite shifted Hessian")
        z = vec(frame, z0)
        point = self.center + vec(self.W, z)
        skip = (~self.keep) | (scale <= 1e-90) | (self.rho < 1e-12)
        point[skip] = ADAM
        require(np.all(abs(norm(z[~skip]) - 1) < 1e-8), "Candidate left unit sphere")
        e1, e2 = self.check(point)
        self.err_gain = max(e1, self.err_gain)
        self.err_norm = max(e2, self.err_norm)
        require(
            np.max(((point - ADAM) * vec(T, point + ADAM)).sum(1)) < 1e-9,
            "Worse than feasible Adam cost",
        )
        return point


def change(candidate, ref):
    return 100 * (candidate.sum() / ref.sum() - 1)


def score(Q, coeff):
    return (vec(Q, coeff) * coeff).sum(-1)


def summarize(y, base, mask, name, period):
    a = y[mask]
    b = base[mask]
    out = dict(method=name, period=period, n_steps=int(mask.sum()))
    out["pooled_pct"] = change(a, b)
    by_task = (a.sum(0) / b.sum(0) - 1) * 100
    out["task_mean_pct"] = float(by_task.mean())
    out["improved_tasks"] = int((by_task < 0).sum())
    out["task_step_win_pct"] = 100 * float((a < b).mean())
    out.update(dict(zip(TASKS, by_task, strict=True)))
    return out


def directions(section, Q):
    """Select before scoring. Leave-one-out produces eight separate proposals."""
    same = section.solve(Q.mean(1))
    # Directly omit each task. Each held-out prediction uses a different
    # direction. These predictions do not form a single training update.
    loo = np.stack(
        [
            section.solve(Q[:, np.arange(Q.shape[1]) != i].mean(1))
            for i in range(Q.shape[1])
        ],
        1,
    )
    prior = np.zeros_like(section.G)
    for j in range(1, len(Q)):
        prior[j] = Q[max(0, j - 32) : j].mean((0, 1))
    past = section.solve(prior)
    require(np.allclose(past[0], ADAM), "No prior data on first step")
    return same, loo, past


def run(record=RECORD, output=HERE / "report"):
    G, gain, Q = extract(record)
    section = Section(G, gain)
    good = section.keep
    t = np.arange(len(gain))
    ref = Q[:, :, 0, 0]
    same, loo, past = directions(section, Q)
    # All costs below use the step's own historical probe(s).
    ys = [score(Q, same[:, None]), score(Q, loo), score(Q, past[:, None])]
    out = []
    for name, y in zip(METHODS, ys, strict=True):
        mask = good.copy()
        if name == "previous_32":
            mask[0] = False
        out.append(summarize(y, ref, mask, name, "all"))
        for i in range(4):
            out.append(
                summarize(
                    y,
                    ref,
                    mask & (t // 400 == i),
                    name,
                    f"steps_{400 * i + 1}-{400 * (i + 1)}",
                )
            )
        discard = t[mask][np.argsort(ref[mask].mean(1))[-16:]]
        out.append(
            summarize(y, ref, mask & ~np.isin(t, discard), name, "without_top16_Adam")
        )
    output.mkdir(parents=True, exist_ok=True)
    save(output / "geometry-response.csv", out)
    detail = []
    for i in t:
        r = dict(
            step=i + 1,
            global_step=i + 12801,
            positive=bool(good[i]),
            Adam_gain=gain[i, 0],
            max_gain=section.optimum[i],
            room_pct=100 * (section.optimum[i] / gain[i, 0] - 1) if good[i] else None,
            max_rotation_deg=section.angle[i] if good[i] else None,
            max_relative_step_difference=2 * section.rho[i] if good[i] else None,
            Adam_q=ref[i].mean(),
        )
        for name, y in zip(METHODS, ys, strict=True):
            r[name + "_q"] = (
                y[i].mean()
                if good[i] and not (name == "previous_32" and i == 0)
                else None
            )
        detail.append(r)
    save(output / "geometry-steps.csv", detail)
    facts = dict(
        source_sha256=SOURCE,
        n=int(good.sum()),
        excl=[12801 + int(i) for i in t[~good]],
        median_room_pct=float(
            100 * np.median(section.optimum[good] / gain[good, 0] - 1)
        ),
        pooled_room_pct=change(section.optimum[good], gain[good, 0]),
        above_5_pct=int((section.optimum[good] > 1.05 * gain[good, 0]).sum()),
        above_10_pct=int((section.optimum[good] > 1.10 * gain[good, 0]).sum()),
        median_angle_deg=float(np.median(section.angle[good])),
        median_max_relative_step_difference=float(np.median(2 * section.rho[good])),
        max_abs_gain_error=section.err_gain,
        max_relative_norm_error=section.err_norm,
    )
    (output / "geometry-summary.json").write_text(json.dumps(facts, indent=2) + "\n")
    return facts


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "report")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))

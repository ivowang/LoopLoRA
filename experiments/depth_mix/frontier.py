"""Post hoc upper boundary of the depth-invariant points in new/old score space."""
from itertools import combinations

from experiments.long_training_retention.catalog import require
from . import policy as p


def match(control, a, r):
    """At fixed expected A, a linear objective needs at most two controls."""
    # Score grid spacing is >= 100/(9*256*2520) pp. Remove only numerical roundoff.
    control = {s: (round(x,10),round(y,10)) for s,(x,y) in control.items()}
    a, r = round(a,10), round(r,10)
    candidates, dominant = [], []
    for label, (x, y) in control.items():
        if x >= a and y >= r and (x > a or y > r):
            dominant.append(label)
        if x == a:
            candidates.append((y, label, label, 0.0))
    for l, h in combinations(sorted(control, key=lambda s: control[s][0]), 2):
        a1, r1 = control[l]
        a2, r2 = control[h]
        if a1 < a < a2:
            t = (a-a1)/(a2-a1)
            candidates.append(((1-t)*r1+t*r2, l, h, t))
    if candidates:
        height, left, right, prob = max(candidates, key=lambda z: z[0])
        diff = r-height
    else:
        height, left, right, prob, diff = None, None, None, None, None
    return dict(left=left, right=right, right_probability=prob, height=height, excess=diff,
                dominated_by=" ".join(dominant))


def analyze(rows):
    points = {r["label"]: (r["A"], r["R"]) for r in rows}
    require(set(points) == set(p.POLICIES) and len(rows) == 19, "Incomplete controls")
    controls = {s: points[s] for s in (p.OLD, *p.CONTROLS, p.CURRENT)}
    return [dict(label=s, A=points[s][0], R=points[s][1], **match(controls, *points[s]))
            for s in p.BINARY[1:-1]]

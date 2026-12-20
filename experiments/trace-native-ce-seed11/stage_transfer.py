"""Decompose audited backward transfer into changes on previously trained tasks."""

import argparse
from math import fsum, isclose, sqrt
from xml.sax.saxutils import escape

from looplora.deferred import _read_json
from . import comparison, trajectory

REPORT = trajectory.REPORT
LABELS = comparison.LABELS | {
    "ours-rank8": "Multi-depth Fisher r8", "ours-rank32": "Multi-depth Fisher r32",
    "without-fisher": "No Fisher", "fisher24": "Fisher (2, 4)", "fisher2": "Fisher (2)",
    "final-fisher": "Final Fisher r8",
}


def decompose(order, matrix, bwt):
    """P[k,i] − P[k−1,i] for i < k, on the same scale as the reported BWT."""
    n = len(order) - 1
    stages = [[(matrix[str(k)][t]["score"] - matrix[str(k-1)][t]["score"]) / n
               for t in order[:k-1]] for k in range(2, n + 2)]
    net = [fsum(row) for row in stages]
    gains = fsum(x for row in stages for x in row if x > 0)
    losses = fsum(x for row in stages for x in row if x < 0)
    if not all(isclose(x, bwt, rel_tol=0., abs_tol=1.e-12) for x in (fsum(net), gains + losses)):
        raise ValueError("Reported BWT does not match the stage contributions.")
    return {"stages": net, "gains": gains, "losses": losses, "bwt": bwt}


def collect(bench, require_complete=False):
    reference = trajectory.INK.BASE.archive()[bench]
    order = reference["order"]
    groups = {}
    for model, heading, arms in (
        ("ouro", "Ouro-1.4B", comparison.TABLE_METHODS),
        ("inkling", "Inkling 2 Mini Base", comparison.TABLE_METHODS),
        ("ouro", "Ouro-1.4B   /   Rank 8 controls", ("without-fisher", "fisher24")),
        ("inkling", "Inkling 2 Mini Base   /   Rank 8 controls", ("without-fisher", "fisher2")),
    ):
        study = f"{model}-{bench}"
        rows = {}
        for arm in arms:
            metrics, _ = trajectory.published(study.replace("-", "_"), arm)
            if metrics is None:
                if require_complete:
                    raise ValueError(f"Missing {study}/{arm}.")
                continue
            if study == "ouro-crg":
                run = comparison.all_runs(reference)[arm]
            elif model == "inkling" and arm in comparison.INKLING_CONTROLS:
                run = comparison.inkling_control(bench, arm)["run"]
            else:
                run = _read_json(trajectory.REPORT / study / f"{arm}.json")["run"]
            rows[arm] = decompose(order, run["matrix"], metrics["bwt"])
        if rows:
            groups[heading] = rows
    return order, groups


def colors(points):
    # Use a fixed diverging scale across tasks and models. Labels retain the tails.
    end = (12, 101, 86) if points >= 0 else (158, 41, 67)
    weight = sqrt(min(1., abs(points) / 2.))
    rgb = [round(a + weight * (b - a)) for a, b in zip((245, 247, 249), end)]
    linear = [(c/255)/12.92 if c <= 10 else ((c/255 + .055)/1.055)**2.4 for c in rgb]
    luminance = sum(w * c for w, c in zip((.2126, .7152, .0722), linear))
    return "#%02x%02x%02x" % tuple(rgb), "#ffffff" if luminance < .179 else "#000000"


def number(points):
    return "0.00" if abs(points) < .005 else f"{points:+.2f}".replace("-", "−")


def render(bench, order, groups):
    """Standalone vector figure for the paper and the repository's Markdown viewer."""
    width, start, end, line = 1390, 264, 1083, 39
    col = (end - start) // (len(order) - 1)
    height = 150 + 54 * len(groups) + line * sum(map(len, groups.values())) + 97
    title = f"{bench.upper()}   /   Contributions to backward transfer"
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans, Arial, sans-serif" role="img">',
           f'<title>{title}</title>',
           '<desc>Changes in scores of earlier tasks by training stage. Read each row from left to right. '
           'Gains plus losses give total backward transfer in percentage points.</desc>',
           '<rect width="100%" height="100%" fill="#ffffff"/>']

    def text(x, y, value, size=17, ink="#152c3b", weight=400, align="middle"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{ink}" '
                   f'font-weight="{weight}" text-anchor="{align}">{escape(str(value))}</text>')

    def rect(x, y, w, h, fill):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')

    muted = "#475e6d"
    text(22, 39, title, 27, weight=700, align="start")
    text(22, 70, "Previously learned tasks   ·   Percentage points   ·   Seed 11", 17, muted, align="start")
    for j, point in enumerate((-2, -1, -.25, 0, .25, 1, 2)):
        x = width - 22 - (7-j)*66
        fill, ink = colors(point)
        rect(x, 25, 66, 34, fill)
        label = ("≤−2" if j == 0 else "≥+2" if j == 6 else f"{point:+g}" if point else "0")
        text(x+33, 48, label.replace("-", "−"), 16, ink)
    text(22, 137, "Method", 17, muted, 700, "start")
    for j, task in enumerate(order[1:]):
        x = start + col*j + col//2
        words = task.split("_")
        text(x, 102, f"Stage {j+2}", 14, muted)
        for i, word in enumerate(words):
            text(x, 130 + 17*i if len(words) > 1 else 138, word, 14 if bench == "crg" else 15,
                 weight=400 if bench == "crg" else 700)
    summary = (("Gains", 1140), ("Losses", 1234), ("BWT", 1329))
    for heading, x in summary:
        text(x, 137, heading, 17, muted, 700)

    y = 150
    for heading, rows in groups.items():
        text(22, y+37, heading, 20, weight=700, align="start")
        y += 54
        for arm, effects in rows.items():
            svg.append(f'<g data-arm="{arm}">')
            text(22, y+25, LABELS[arm], 18, align="start")
            for j, effect in enumerate(effects["stages"]):
                x = start + col*j
                points = 100 * effect
                fill, ink = colors(points)
                rect(x, y, col-2, line-2, fill)
                text(x+col//2, y+25, number(points), 17, ink)
            for label, x in summary:
                value = effects[label.lower()]
                text(x, y+25, number(100 * value), 18, weight=700 if label == "BWT" else 400)
            svg.append("</g>")
            y += line
    rect(22, y+16, width-44, 1, "#b0bec7")
    text(22, y+46, f"Each stage sums score changes on earlier tasks and divides by {len(order)-1}. "
         "The unrounded stage contributions sum to BWT.", 16, muted, align="start")
    text(22, y+73, "Gains and losses sum positive and negative changes separately across tasks and stages. "
         "Color saturates at ±2 points.", 16, muted, align="start")
    return "\n".join([*svg, "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    figures = {}
    for bench in ("trace", "crg"):
        order, groups = collect(bench, args.require_complete)
        figures[bench] = render(bench, order, groups)
        print(bench, sum(map(len, groups.values())), "verified trajectories")
    for bench, svg in figures.items():
        (REPORT / f"{bench}-stage-transfer.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()

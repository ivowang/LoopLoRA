"""Static scientific plots. No inferred points, data-dependent axes, or smoothed curves."""
from argparse import ArgumentParser
import csv
from math import isnan, nan
from os import environ
from pathlib import Path
from experiments.ouro_peft_scaling.figure import INK, MUTED, GRID_LINE, style
from experiments.ouro_peft_scaling.report import LABELS
from .protocol import GRID, HERE, TAGS, settings, check
from .variant import report_dir


def read_series(tag, folder):
    _, _, tasks, _ = settings(tag)
    with (folder/'comparison.csv').open() as f:
        raw = list(csv.DictReader(f))
    points = sorted({int(r['examples']) for r in raw})
    expected = [(n, t) for n in points for t in tasks]
    check([(int(r['examples']), r['task']) for r in raw] == expected and
          set(points) <= set(GRID) and len(points) >= 2, "Need two or more complete pairs")
    by_key = {(int(r['examples']), r['task']): r for r in raw}
    with (folder/"scores.csv").open() as f:
        scores = list(csv.DictReader(f))
    actual = {(int(r["examples"]), r["task"], r["arm"]):float(r["score_pct"]) for r in scores}
    check(all(r["tag"] == tag for r in scores) and len(scores) == len(actual) == 2*len(expected),
          "Unpaired figure data")
    for n,t in expected:
        for arm,col in (("mixed","mixed_pct"),(f"cl{n//1000:03d}","sequential_pct")):
            check(actual.get((n,t,arm)) == float(by_key[n,t][col]), "Figure differs from scored rows")
    packed = False
    if tag == "ouro-trace":
        paths = {r.get("training_path") for r in scores}
        check(paths in ({"packed"},{"native-sdpa"}), "Mixed or unidentified training paths")
        packed = paths == {"packed"}
        other = "ouro-trace" if packed else "ouro-trace-packed"
        check(folder.resolve() != (HERE/"report"/other).resolve(), "Incorrect Ouro plot directory")
    data = {}
    for arm in ('mixed', 'sequential'):
        series = [[float(by_key[n,t][arm+'_pct']) if (n,t) in by_key else nan for n in GRID] for t in tasks]
        check(all(0 <= x <= 100 for y in series for x in y if not isnan(x)), "Task score outside range")
        data[arm] = series
    return points, data, packed


def draw(tag, points, data, modes, *, packed=False):
    from matplotlib import pyplot as plt
    model, bench, tasks, depth = settings(tag)
    trace = bench == 'trace'
    epoch = 7047 if trace else 16000
    model_label = "Ouro-1.4B Base" if model == "ouro" else "Inkling 2 Mini Base"
    if model == "ouro":
        model_label += " · Packed comparison" if packed else " · Native SDPA"
    labels = tasks if trace else LABELS
    count = 1683 if trace else 2560
    single = len(modes) == 1
    fig = plt.figure(figsize=(8.6, 7.3) if single else (14.8, 7.0), facecolor="white")
    for k, arm in enumerate(modes):
        rect = [.102, .333, .86, .524] if single else [.057+.496*k, .273, .42, .584]
        ax = fig.add_axes(rect)
        ax.set_xscale("log", base=2)
        ax.set_xlim(GRID[0]/1.2, GRID[-1]*1.2)
        ax.set_ylim(-3, 103)
        ax.set_xticks(GRID, [f"{x//1000}k" for x in GRID])
        ax.set_yticks(range(0, 101, 20))
        ax.tick_params(length=0, labelsize=10, pad=7, colors=MUTED)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID_LINE, linewidth=.75)
        ax.grid(axis='x', color="#E9EFF4", linewidth=.6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel('Training examples seen', color=INK, labelpad=9)
        ax.set_ylabel('Dev task score (%)' if trace else 'Dev pass@1 (%)', color=INK, labelpad=8)
        title, detail = (('Mixed LoRA', 'Checkpoints from a single run') if arm == 'mixed'
                         else ('Sequential LoopLoRA', 'Final scores of independent runs'))
        ax.text(0, 1.145, title, fontsize=16, color=INK, weight='bold', transform=ax.transAxes)
        ax.text(0, 1.068, detail, fontsize=11, color=MUTED, transform=ax.transAxes)
        ax.axvline(epoch, color='#879AA9', ls=(0,(2,3)), lw=1.2, zorder=1)
        handles = []
        for i, values in enumerate(data[arm]):
            line, = ax.plot(GRID, values, label=labels[i], **style(i))
            check(tuple(line.get_xdata()) == GRID and
                  [a for a in line.get_ydata() if not isnan(a)] == [x for x in values if not isnan(x)] and
                  sum(not isnan(a) for a in line.get_ydata()) == len(points), "Changed graph coordinates")
            handles.append(line)
    cols = 2 if single else len(tasks)//2
    ids = [i for first in range(cols) for i in range(first, len(tasks), cols)]
    fig.legend(handles=[handles[i] for i in ids], loc='center', bbox_to_anchor=(.51, .137 if single else .102),
               ncols=cols, frameon=False, handlelength=2.4, columnspacing=2.8, fontsize=10.5,
               labelspacing=.55)
    notes = [model_label, bench.upper(), f"d = {depth}", f"{count:,} dev examples",
             f"Dotted line at one epoch ({epoch:,})"]
    if len(points) < len(GRID):
        notes.append(f"{len(points)} / {len(GRID)} budgets verified")
    # Single Ouro panels have both a training-path label and an interim count.
    separator = " · " if single and model == "ouro" and len(points) < len(GRID) else "   ·   "
    note = separator.join(notes)
    foot = fig.text(.5, .023, note, fontsize=8.5 if single else 9.3, color=MUTED, ha="center")
    fig.canvas.draw()
    area = foot.get_window_extent().transformed(fig.transFigure.inverted())
    check(area.x0 > .01 and area.x1 < .99 and area.y0 > 0, "Figure footnote outside margins")
    return fig


def render(tag, folder):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    mpl.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'pdf.fonttype':42, 'text.color':INK,
                         'svg.fonttype':'none', 'svg.hashsalt':tag})
    points, data, packed = read_series(tag, folder)
    for name, modes in (('curves', ('mixed','sequential')), ('mixed', ('mixed',)), ('sequential', ('sequential',))):
        fig = draw(tag, points, data, modes, packed=packed)
        for ext, meta in (("pdf", {"CreationDate":None}), ("svg", {"Date":None}), ("png", {})):
            path = folder/f'{name}.{ext}'
            fig.savefig(path, dpi=220, metadata=meta)
            if ext == 'svg':
                path.write_text(''.join(line.rstrip()+'\n' for line in path.read_text().splitlines()))
        plt.close(fig)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument('tag', choices=TAGS)
    cli.add_argument('--out', type=Path)
    args = cli.parse_args()
    render(args.tag, args.out or (report_dir(args.tag) if "REP_ROOT" in environ else HERE/'report'/args.tag))

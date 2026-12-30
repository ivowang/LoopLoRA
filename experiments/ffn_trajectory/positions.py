"""Compare position interventions offline, and optionally check the original inputs on CPU."""
from statistics import fmean

from experiments.long_training_retention.catalog import digest, require
from . import records as a


def check_inputs(panel, indices, rows, bos):
    require(digest(indices) == panel['ids'] and len(rows) == len(indices) == panel['rows']
            and all(row is not None for row in rows)
            and sum(len(row.ids) - 1 for row in rows) == panel['input']
            and sum(len(row.target_ids) for row in rows) == panel['tokens'],
            'Different probe inputs')
    require(bos is not None and all(row.ids[0] == bos for row in rows), 'First token differs from BOS')
    return min(len(row.ids) - len(row.target_ids) for row in rows)


def audit():
    import os
    from transformers import AutoTokenizer
    from experiments.inflora_scaling import protocol as p
    from looplora.training import encode_pair
    from . import runtime

    tok = AutoTokenizer.from_pretrained(os.environ['LOOPLORA_OURO_SNAPSHOT'],
                                        trust_remote_code=True, local_files_only=True)
    for tag in a.TAGS:
        indices = runtime.splits(tag, p.plan(tag, 256000))
        data = p.inputs(tag, 'train')
        unique, lengths = set(), []
        n = 0
        for g in a.check(tag, 'probe')['rows']:
            for cell in g['tasks']:
                j = cell['position'] - 1
                held = indices[j][2]
                ids = held if j + 1 == g['stage'] else held[:16]
                rows = [encode_pair(tok, data[j][i], 2048) for i in ids]
                lengths.append(check_inputs(cell, ids, rows, tok.bos_token_id))
                unique.update((j, i) for i in ids)
                n += len(ids)
        require(min(lengths) > 1, 'First token is also a supervised position')
        print(tag, 'BOS ID', tok.bos_token_id, 'rows', n, 'unique task-row pairs', len(unique),
              'min prefix length', min(lengths))


def counts(groups, rate, arm):
    """Count paired old task cells, independently of per-switch macro averaging."""
    lower = total = 0
    for group in groups:
        require(len(group['tasks']) == group['stage'], 'Wrong panel size')
        for task in group['tasks'][:-1]:
            def kl(name):
                value, = [x['kl'] for x in task['trials'] if x['arm'] == name and x['rho'] == rate]
                return value
            lower += int(kl(arm + '_rest') < kl(arm))
            total += 1
    return lower, total


def plot(rows, rates):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from .display import STYLE

    labels = [(t, rate, arm) for t in a.TAGS for rate in rates for arm in ('MM', 'TT')]
    marks = [('', 'All positions', '#344e78', 'o', -.21),
             ('_first', 'First only', '#ce602b', 's', 0),
             ('_rest', 'All except first', '#007c74', 'D', .21)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13, 7.2), sharey=True)
        fig.subplots_adjust(left=.223, right=.975, bottom=.153, top=.77, wspace=.16)
        fig.text(.038, .94, 'Where the FFN update is applied', weight='bold', fontsize=18)
        fig.text(.038, .887, 'Matched channels   /   MM reads loop 4, TT reads all four loops.   '
                 'Each mask is applied separately at the same nominal step.', color='#49637d', fontsize=11)
        fig.legend(handles=[Line2D([], [], lw=0, marker=m, color=c, label=name, markersize=7)
                            for _, name, c, m, _ in marks], loc='upper right', frameon=False, ncol=3,
                   bbox_to_anchor=(.982, .973))
        for ax, (field, title, unit) in zip(axes, [
                ('kl', 'Old tasks   /   forward KL', 'nats per target token, log scale'),
                ('new', 'New task   /   CE reduction', 'nats per target token'),
                ('old_rms', 'Old tasks   /   write RMS', 'relative to layer scale, × 1,000')], strict=True):
            ax.set_title(title, loc='left', weight='bold', pad=9)
            ax.set_xlabel(unit, fontsize=9.5)
            ax.grid(axis='x', color='#dbe4ec')
            ax.tick_params(axis='y', length=0, pad=12)
            if field == 'kl':
                ax.set_xscale('log')
                ax.set_xlim(.00027, .25)
                ax.set_xticks([.0005, .002, .01, .05, .2], ['0.0005', '0.002', '0.01', '0.05', '0.2'])
                ax.minorticks_off()
            else:
                ax.set_xlim(0, 1.32 if field == 'new' else 1.14)
            for i, (tag, rate, arm) in enumerate(labels):
                if i % 2 == 0:
                    ax.axhspan(i - .48, i + .48, color='#f0f5fa', zorder=-1)
                for suffix, _, color, marker, offset in marks:
                    value = fmean(x[field] for x in rows if x['tag'] == tag and x['rho'] == rate
                                  and x['arm'] == arm + suffix)
                    ax.scatter(value * (1000 if field == 'old_rms' else 1), i + offset,
                               marker=marker, color=color, s=38, edgecolor='white', lw=.6, zorder=4)
            ax.axhline(3.5, color='#95a9bf', lw=1)
            ax.set_ylim(len(labels)-.5, -.5)
        axes[0].set_yticks(range(len(labels)),
                          [f"{tag.split('-')[-1].upper()}      {rate:.4f}      {arm}" for tag, rate, arm in labels])
        fig.text(.038, .035, 'Ouro-1.4B   ·   fixed gold prefixes   ·   mean over independent switches   ·   '
                 'temporary steps only, before branch training', color='#49637d', fontsize=10)
        fig.savefig(a.REPORT/'positions.png', dpi=155, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    audit()

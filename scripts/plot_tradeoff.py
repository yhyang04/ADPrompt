"""Accuracy-fairness trade-off figure: one point per prompting method and pre-training strategy
(50-shot, mean over the seeds of each run); the y-axis is the average fairness gap (dSP + dEO) / 2.

Example:
    python scripts/plot_tradeoff.py --results results/main_results --out logs/tradeoff/tradeoff.pdf
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--results", required=True, help="directory with the result files of all methods")
p.add_argument("--out", required=True, help="output file (.pdf or .png)")
p.add_argument("--datasets", nargs="+", default=["credit", "german", "pokec_n", "pokec_z"],
               choices=["credit", "german", "pokec_n", "pokec_z"], help="datasets to draw, one panel each (default: all four)")
args = p.parse_args()

DS = [(d, {'credit': 'Credit', 'german': 'German', 'pokec_n': 'Pokec_n', 'pokec_z': 'Pokec_z'}[d]) for d in args.datasets]
PT = [('infomax', 'InfoMax', 'o'), ('graphcl', 'GraphCL', 's'), ('gae', 'GAE', '^'), ('bgrl', 'BGRL', 'D')]
MT = [('graphprompt', 'GraphPrompt', '#3F74D1'), ('gpf', 'GPF', '#4DAF7C'), ('gpf_plus', 'GPF+', '#E8A838'),
      ('selfpro', 'Self-pro', '#5A6270'), ('fprompt', 'FPrompt', '#A0522D'), ('adprompt_lam50', 'ADPrompt (ours)', '#E8704A')]
def point(ds, pt, m):
    d = json.load(open(f"{args.results}/{ds}_binary_gcn_{pt}_{m}_50shot.json"))
    f = lambda k: float(f"{100 * np.mean([r[k] for r in d['runs']]):.2f}")
    return f('test_acc'), (f('test_deo') + f('test_dsp')) / 2
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
fig, axes = plt.subplots(1, len(DS), figsize=(3.8 * len(DS), 3.4), squeeze=False); axes = axes[0]
for ax, (ds, dn) in zip(axes, DS):
    ax.set_facecolor('#F3F3F3'); ax.set_axisbelow(True); ax.grid(linestyle=':', color='#BDBDBD', linewidth=0.7)
    for m, _, col in MT:
        ours = m.startswith('adprompt')
        for pt, _, mk in PT:
            x, y = point(ds, pt, m)
            if ours: ax.scatter(x, y, s=330, marker=mk, color=col, alpha=0.22, linewidths=0, zorder=3)
            ax.scatter(x, y, s=120 if ours else 55, marker=mk, color=col, edgecolors='#1A1A1A', linewidths=1.6 if ours else 0.7, zorder=4 if ours else 2)
    ax.set_title(dn, fontsize=12, fontweight='bold'); ax.set_xlabel('Accuracy (%)  (higher →)', fontsize=9.5, fontweight='bold'); ax.tick_params(labelsize=8.5)
    ax.margins(0.09)
axes[0].set_ylabel('Avg. fairness gap (%)  (↓ lower)', fontsize=9.5, fontweight='bold')
a = axes[0]; a.annotate('', xy=(0.90, 0.60), xytext=(0.66, 0.88), xycoords='axes fraction', arrowprops=dict(arrowstyle='->', color='#B5432F', lw=1.8))
a.text(0.86, 0.80, 'Better', transform=a.transAxes, color='#B5432F', fontsize=10, fontweight='bold', ha='center', va='bottom')
h1 = [Line2D([], [], marker='o', linestyle='', markersize=10 if m.startswith('adprompt') else 7.5, markerfacecolor=c, markeredgecolor='#1A1A1A', markeredgewidth=1.6 if m.startswith('adprompt') else 0.7, label=n) for m, n, c in MT]
h2 = [Line2D([], [], marker=mk, linestyle='', markersize=7.5, markerfacecolor='#B0B0B0', markeredgecolor='#1A1A1A', markeredgewidth=0.7, label=n) for _, n, mk in PT]
l1 = fig.legend(handles=h1, loc='upper center', ncol=6 if len(DS) > 2 else 3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.22 if len(DS) > 2 else 1.30), title='Method', title_fontproperties={'weight': 'bold', 'size': 10})
fig.legend(handles=h2, loc='upper center', ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.08), title='Pre-training strategy', title_fontproperties={'weight': 'bold', 'size': 10})
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(args.out, bbox_inches='tight')
print('wrote', args.out)

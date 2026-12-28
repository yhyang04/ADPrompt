"""Ablation figure: ADPrompt, ADPrompt without AFR and ADPrompt without AMC under InfoMax and GraphCL
pre-training (50-shot, mean over the seeds of each run).

Example:
    python scripts/plot_ablation.py --full results/main_results --ablation results/ablation \
        --out logs/ablation/ablation.pdf
    python scripts/plot_ablation.py ... --pretrains infomax        # one pre-training strategy only
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--full", required=True, help="directory with the runs of the full model")
p.add_argument("--ablation", required=True, help="directory with the runs without AFR / without AMC")
p.add_argument("--out", required=True, help="output file (.pdf or .png)")
p.add_argument("--pretrains", nargs="+", default=["infomax", "graphcl"], choices=["infomax", "graphcl"],
               help="pre-training strategies to draw, one row each (default: both)")
args = p.parse_args()

DS = [('credit', 'Credit'), ('german', 'German'), ('pokec_n', 'Pokec_n'), ('pokec_z', 'Pokec_z')]
NAMES = {'infomax': 'InfoMax', 'graphcl': 'GraphCL'}
PT = [(pt, f"({'ab'[i]}) {NAMES[pt]}" if len(args.pretrains) > 1 else NAMES[pt]) for i, pt in enumerate(args.pretrains)]
VAR = [(args.full, 'adprompt_lam50', 'ADPrompt', '#AED0BC'),
       (args.ablation, 'adprompt-noAFR_lam50', 'ADPrompt without AFR', '#8FB1DC'),
       (args.ablation, 'adprompt-noAMC_lam50', 'ADPrompt without AMC', '#DDAA80')]
MET = [('test_acc', 'Accuracy', 'Accuracy (↑)', (50, 75)), ('test_deo', 'ΔEO', 'ΔEO (↓)', (0, 14)), ('test_dsp', 'ΔSP', 'ΔSP (↓)', (0, 14))]

def val(folder, ds, pt, m, k):
    d = json.load(open(f"{folder}/{ds}_binary_gcn_{pt}_{m}_50shot.json"))
    return float(f"{100 * np.mean([r[k] for r in d['runs']]):.2f}")
V = {(ds, pt, m, k): val(f, ds, pt, m, k) for ds, _ in DS for pt, _ in PT for f, m, _, _ in VAR for k, *_ in MET}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.weight': 'bold', 'axes.labelweight': 'bold', 'pdf.fonttype': 42})
fig, axes = plt.subplots(len(PT), 3, figsize=(11.4, 0.6 + 2.7 * len(PT)), sharey=True, squeeze=False)
h = 0.26
for r, (pt, ptn) in enumerate(PT):
    for c, (k, short, title, lim) in enumerate(MET):
        ax = axes[r, c]; ax.set_facecolor('#F3F3F3'); ax.set_axisbelow(True)
        ax.grid(axis='x', linestyle='--', color='#CFCFCF', linewidth=0.8)
        for i, (ds, _) in enumerate(DS):
            for j, (_, m, lab, col) in enumerate(VAR):
                y = i + (j - 1) * h; v = V[ds, pt, m, k]
                ax.barh(y, v, height=h, color=col, edgecolor='#1F2A36', linewidth=0.8, label=lab if (r, c, i) == (0, 0, 0) else None)
                ax.text(v + (lim[1] - lim[0]) * 0.012, y, f"{v:.2f}", va='center', ha='left', fontsize=7.2, fontweight='bold' if j == 0 else 'normal')
        ax.set_xlim(*lim); ax.set_ylim(len(DS) - 0.5, -0.5); ax.set_yticks(range(len(DS))); ax.set_yticklabels([n for _, n in DS], fontsize=10)
        ax.tick_params(axis='x', labelsize=9)
        if r == 0: ax.set_title(title, fontsize=11.5, fontweight='bold')
        if r == len(PT) - 1: ax.set_xlabel(f"{short} (%)", fontsize=10)
        if c == 0: ax.set_ylabel(ptn, fontsize=11.5, labelpad=10)
hd, lb = axes[0, 0].get_legend_handles_labels()
fig.legend(hd[::-1], lb[::-1], loc='upper center', ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95 if len(PT) > 1 else 0.91)); fig.savefig(args.out, bbox_inches='tight')
print('wrote', args.out)

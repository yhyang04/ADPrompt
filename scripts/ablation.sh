#!/usr/bin/env bash
# Ablation of the two prompts: ADPrompt without AFR and without AMC under InfoMax and GraphCL
# pre-training, 50-shot, seeds 0-9.  The runs of the full model are those of the main results
# (scripts/main_results.sh).
#
#   bash scripts/ablation.sh
#
# The table is saved to logs/ablation/ablation.md and the figure to logs/ablation/ablation.pdf.
source "$(dirname "$0")/common.sh"

for d in $DATASETS; do for p in infomax graphcl; do
  run ablation --dataset "$d" --pretrain "$p" --no_afr
  run ablation --dataset "$d" --pretrain "$p" --no_amc
done; done

collect ablation --results results/ablation results/main_results --method adprompt --pretrains infomax graphcl
$PYTHON scripts/plot_ablation.py --full results/main_results --ablation results/ablation --out logs/ablation/ablation.pdf

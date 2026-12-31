#!/usr/bin/env bash
# Ablation of the two prompts: ADPrompt, ADPrompt without AFR and ADPrompt without AMC on 4 datasets x
# 4 pre-training strategies, 50-shot, seeds 0-29.  The runs of the full model with seeds 0-9 are those
# of the main results (scripts/main_results.sh).
#
#   bash scripts/ablation.sh
#
# The tables and tests are saved to logs/ablation/ablation.md and the figure to logs/ablation/ablation.pdf.
source "$(dirname "$0")/common.sh"

for d in $DATASETS; do for p in $PRETRAINS; do
  run ablation --dataset "$d" --pretrain "$p" --no_afr
  run ablation --dataset "$d" --pretrain "$p" --no_amc
  run ablation_s10_29 --dataset "$d" --pretrain "$p" --seeds $(seq 10 29)
  run ablation_s10_29 --dataset "$d" --pretrain "$p" --seeds $(seq 10 29) --no_afr
  run ablation_s10_29 --dataset "$d" --pretrain "$p" --seeds $(seq 10 29) --no_amc
done; done

$PYTHON scripts/ablation_summary.py --results results/main_results results/ablation results/ablation_s10_29 \
  --figure logs/ablation/ablation.pdf | tee logs/ablation/ablation.md

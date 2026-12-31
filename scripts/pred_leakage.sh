#!/usr/bin/env bash
# Sensitive information in the predictions: how well the sensitive attribute of the test nodes can be
# inferred from the predicted probability alone (leakage AUC, see adprompt/metrics.py).  ADPrompt, its two
# ablations and the seven compared methods on 4 datasets x 4 pre-training strategies, 50-shot, seeds 0-9.
#
#   bash scripts/pred_leakage.sh
#
# The tables and tests are saved to logs/pred_leakage/pred_leakage.md.
source "$(dirname "$0")/common.sh"

for d in $DATASETS; do for p in $PRETRAINS; do
  run pred_leakage --dataset "$d" --pretrain "$p"
  run pred_leakage --dataset "$d" --pretrain "$p" --no_afr
  run pred_leakage --dataset "$d" --pretrain "$p" --no_amc
  for m in $BASELINES; do
    run_baseline pred_leakage --dataset "$d" --pretrain "$p" --method "$m"
  done
done; done

$PYTHON scripts/leakage_summary.py --results results/pred_leakage | tee logs/pred_leakage/pred_leakage.md

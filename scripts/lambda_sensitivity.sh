#!/usr/bin/env bash
# Sensitivity to the trade-off parameter lambda: ADPrompt with lambda = 0, 1, ..., 10, 20, 100, 200
# on the four datasets under GraphCL pre-training (50-shot, seeds 0-9).  lambda = 0 removes the
# adversarial term.  The runs with lambda = 50 are those of the main results
# (scripts/main_results.sh).
#
#   bash scripts/lambda_sensitivity.sh
#   LAMS="0 50 200" LAMBDA_PRETRAINS="infomax gae" bash scripts/lambda_sensitivity.sh   # other choices
#
# The table is saved to logs/lambda_sensitivity/lambda_sensitivity.md.
source "$(dirname "$0")/common.sh"

LAMS="${LAMS:-0 1 2 3 4 5 6 7 8 9 10 20 100 200}"
LAMBDA_PRETRAINS="${LAMBDA_PRETRAINS:-graphcl}"

for p in $LAMBDA_PRETRAINS; do for d in $DATASETS; do for l in $LAMS; do
  run lambda_sensitivity --dataset "$d" --pretrain "$p" --lam "$l"
done; done; done

collect lambda_sensitivity --results results/lambda_sensitivity results/main_results --method adprompt \
  --pretrains $LAMBDA_PRETRAINS --std

#!/usr/bin/env bash
# Sensitivity to the trade-off parameter lambda: ADPrompt with lambda = 0, 1, ..., 10, 20, 100, 200
# on the four datasets under GraphCL pre-training, and lambda = 0, 1, 2, 5, 10, 20, 100, 200 under the
# other three pre-training strategies (50-shot, seeds 0-9).  lambda = 0 removes the adversarial term.  The runs with lambda = 50 are those of the main results
# (scripts/main_results.sh).
#
#   bash scripts/lambda_sensitivity.sh
#
# The table is saved to logs/lambda_sensitivity/lambda_sensitivity.md.
source "$(dirname "$0")/common.sh"

for p in $PRETRAINS; do for d in $DATASETS; do
  LAMS="0 1 2 5 10 20 100 200"
  if [ "$p" = graphcl ]; then LAMS="0 1 2 3 4 5 6 7 8 9 10 20 100 200"; fi
  for l in $LAMS; do
    run lambda_sensitivity --dataset "$d" --pretrain "$p" --lam "$l"
  done
done; done

collect lambda_sensitivity --results results/lambda_sensitivity results/main_results --method adprompt --std

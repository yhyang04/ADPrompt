#!/usr/bin/env bash
# Main results: 50-shot node classification on 4 datasets x 4 pre-training strategies, mean±std
# over ten runs (seeds 0-9).
#
#   bash scripts/main_results.sh
#
# ADPrompt and the seven compared methods are run with the same seeds, pre-trained encoders,
# splits and k-shot samples.
source "$(dirname "$0")/common.sh"

for d in $DATASETS; do for p in $PRETRAINS; do
  run main_results --dataset "$d" --pretrain "$p"
  for m in $BASELINES; do
    run_baseline main_results --dataset "$d" --pretrain "$p" --method "$m"
  done
done; done

collect main_results --results results/main_results --std

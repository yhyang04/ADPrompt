#!/usr/bin/env bash
# Main results: 50-shot node classification on 4 datasets x 4 pre-training strategies, mean±std
# over ten runs (seeds 0-9).
#
#   bash scripts/main_results.sh
#
# The script runs ADPrompt.  The logs and result files of the compared methods in
# logs/main_results/ and results/main_results/ come from the same seeds, encoders, splits and
# k-shot samples; their implementations are not part of this repository.
source "$(dirname "$0")/common.sh"

for d in $DATASETS; do for p in $PRETRAINS; do
  run main_results --dataset "$d" --pretrain "$p"
done; done

collect main_results --results results/main_results --std

#!/usr/bin/env bash
# 10-shot results on 4 datasets x 4 pre-training strategies, mean±std over ten runs (seeds 0-9).
#
#   bash scripts/ten_shot.sh
#
# The script runs ADPrompt.  The logs and result files of the compared methods are in
# logs/ten_shot/ and results/ten_shot/ (same seeds, encoders, splits and k-shot samples).
source "$(dirname "$0")/common.sh"

for d in $DATASETS; do for p in $PRETRAINS; do
  run ten_shot --dataset "$d" --pretrain "$p" --shots 10
done; done

collect ten_shot --results results/ten_shot --shots 10 --std

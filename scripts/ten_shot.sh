#!/usr/bin/env bash
# 10-shot results on 4 datasets x 4 pre-training strategies, mean±std over ten runs (seeds 0-9).
#
#   bash scripts/ten_shot.sh
#
# ADPrompt and the seven compared methods are run with the same seeds, pre-trained encoders,
# splits and k-shot samples.
source "$(dirname "$0")/common.sh"

for d in $DATASETS; do for p in $PRETRAINS; do
  run ten_shot --dataset "$d" --pretrain "$p" --shots 10
  for m in $BASELINES; do
    run_baseline ten_shot --dataset "$d" --pretrain "$p" --shots 10 --method "$m"
  done
done; done

collect ten_shot --results results/ten_shot --shots 10 --std

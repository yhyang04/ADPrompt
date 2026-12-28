#!/usr/bin/env bash
# Multi-class (four-class) node classification on the four datasets with InfoMax pre-training,
# 50-shot, mean±std over ten runs (seeds 0-9).
#
#   bash scripts/multiclass.sh
#
# The script runs ADPrompt.  The logs and result files of the compared methods are in
# logs/multiclass/ and results/multiclass/ (same seeds, encoders, splits and k-shot samples).
source "$(dirname "$0")/common.sh"

for d in $DATASETS; do
  run multiclass --dataset "$d" --task multiclass --pretrain infomax
done

collect multiclass --results results/multiclass --task multiclass --pretrains infomax --std

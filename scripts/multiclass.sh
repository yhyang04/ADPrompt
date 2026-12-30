#!/usr/bin/env bash
# Multi-class (four-class) node classification on the four datasets with InfoMax pre-training,
# 50-shot, mean±std over ten runs (seeds 0-9).
#
#   bash scripts/multiclass.sh
#
# ADPrompt is compared with Cls. only, Adv. learning, GPF, GPF+ and FPrompt on the same seeds,
# pre-trained encoders, splits and k-shot samples.
source "$(dirname "$0")/common.sh"

for d in $DATASETS; do
  run multiclass --dataset "$d" --task multiclass --pretrain infomax
  for m in cls_only adv_learning gpf gpf_plus fprompt; do
    run_baseline multiclass --dataset "$d" --task multiclass --pretrain infomax --method "$m"
  done
done

collect multiclass --results results/multiclass --task multiclass --pretrains infomax --std

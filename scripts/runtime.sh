#!/usr/bin/env bash
# Running time: wall-clock time of the 300-epoch prompt-tuning run, peak GPU memory and number of
# trainable parameters of ADPrompt, averaged over three runs (seeds 0-2) on a single GPU.
#
#   bash scripts/runtime.sh
#
# Pre-training is not part of the measured time.  Time and memory depend on the GPU.
source "$(dirname "$0")/common.sh"

for d in $DATASETS; do for p in infomax graphcl; do
  run runtime --dataset "$d" --pretrain "$p" --seeds 0 1 2
done; done

collect runtime --results results/runtime --metrics time_s gpu_mem_gb num_trainable --raw

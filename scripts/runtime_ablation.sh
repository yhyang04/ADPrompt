#!/usr/bin/env bash
# Running time and peak GPU memory of ADPrompt with and without structure prompts (AMC), averaged
# over three runs (seeds 0-2) on a single GPU.  The rows of the full model are those of
# scripts/runtime.sh, measured on the same GPU.
#
#   bash scripts/runtime_ablation.sh
source "$(dirname "$0")/common.sh"

for d in $DATASETS; do for p in infomax graphcl; do
  run runtime_ablation --dataset "$d" --pretrain "$p" --seeds 0 1 2 --no_amc
done; done

collect runtime_ablation --results results/runtime_ablation results/runtime --method adprompt --metrics time_s gpu_mem_gb --raw

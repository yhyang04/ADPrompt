#!/usr/bin/env bash
# Running time and peak GPU memory of the prompting methods (GPF, GPF+, FPrompt, ADPrompt) on Credit
# and Pokec_n under GraphCL pre-training, averaged over three runs (seeds 0-2) on a single GPU.
#
#   bash scripts/runtime_comparison.sh
#
# The rows of ADPrompt are those of scripts/runtime.sh (results/runtime/).  Time and memory depend
# on the GPU; all four methods have to be timed on the same one.
source "$(dirname "$0")/common.sh"

for d in credit pokec_n; do for m in gpf gpf_plus fprompt; do
  run_baseline runtime_comparison --dataset "$d" --pretrain graphcl --method "$m" --seeds 0 1 2
done; done

collect runtime_comparison --results results/runtime_comparison results/runtime --datasets credit pokec_n \
  --pretrains graphcl --metrics time_s gpu_mem_gb num_trainable --raw

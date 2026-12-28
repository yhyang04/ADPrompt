#!/usr/bin/env bash
# Other backbones: ADPrompt with a GraphSAGE, a GAT and a GIN backbone on Credit with InfoMax
# pre-training, 50-shot, seeds 0-9.
#
#   bash scripts/backbone.sh
#
# The script runs ADPrompt.  The logs and result files of the compared methods are in
# logs/backbone/ and results/backbone/ (same seeds, encoders, splits and k-shot samples).
source "$(dirname "$0")/common.sh"

for b in sage gat gin; do
  run backbone --dataset credit --pretrain infomax --backbone "$b"
done

# one table per backbone, saved to logs/backbone/backbone.md
: > logs/backbone/backbone.md
for b in sage gat gin; do
  echo "Backbone: $b" | tee -a logs/backbone/backbone.md
  python scripts/collect_results.py --results results/backbone --backbone "$b" --datasets credit \
    --pretrains infomax --std | tee -a logs/backbone/backbone.md
done

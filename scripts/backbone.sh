#!/usr/bin/env bash
# Other backbones: ADPrompt with a GraphSAGE, a GAT and a GIN backbone on Credit with InfoMax
# pre-training, 50-shot, seeds 0-9.
#
#   bash scripts/backbone.sh
#
# ADPrompt is compared with GPF, GPF+ and FPrompt on the same seeds, pre-trained encoders, splits
# and k-shot samples.
source "$(dirname "$0")/common.sh"

for b in sage gat gin; do
  run backbone --dataset credit --pretrain infomax --backbone "$b"
  for m in gpf gpf_plus fprompt; do
    run_baseline backbone --dataset credit --pretrain infomax --backbone "$b" --method "$m"
  done
done

# one table per backbone, saved to logs/backbone/backbone.md
: > logs/backbone/backbone.md
for b in sage gat gin; do
  echo "Backbone: $b" | tee -a logs/backbone/backbone.md
  $PYTHON scripts/collect_results.py --results results/backbone --backbone "$b" --datasets credit \
    --pretrains infomax --std | tee -a logs/backbone/backbone.md
done

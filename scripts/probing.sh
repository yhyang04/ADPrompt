#!/usr/bin/env bash
# Sensitive-attribute probing: a logistic-regression probe is fitted on the frozen final-layer
# representations of the training nodes to predict the sensitive attribute and evaluated on the
# test nodes (AUC and balanced accuracy; 50% is chance).  ADPrompt without AFR and without AMC on
# Credit with GAE pre-training, 50-shot, seeds 0-9.  The run of the full model and the runs of the
# compared methods (including the frozen encoder without prompts, "cls_only") are those of the
# main results (scripts/main_results.sh), whose result files already contain the probe metrics.
#
#   bash scripts/probing.sh
#
# The table is saved to logs/probing/probing.md.
source "$(dirname "$0")/common.sh"

run probing --dataset credit --pretrain gae --no_afr
run probing --dataset credit --pretrain gae --no_amc

collect probing --results results/probing results/main_results --datasets credit --pretrains gae \
  --metrics probe_auc probe_bal_acc --std

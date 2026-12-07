#!/usr/bin/env bash
# Run the ADPrompt experiments of the paper. Usage (from the repository root):
#
#   bash scripts/reproduce.sh main          # Tables 1 and 5  (50-shot, 4 datasets x 4 strategies)
#   bash scripts/reproduce.sh fewshot       # Table 4         (10-shot)
#   bash scripts/reproduce.sh ablation      # Figures 5-6, Tables 9 and 13 (w/o AFR, w/o AMC)
#   bash scripts/reproduce.sh placement     # Table 12        (structure prompt at a single layer)
#   bash scripts/reproduce.sh lambda        # Figure 4        (trade-off lambda, GraphCL)
#   bash scripts/reproduce.sh multiclass    # Table 6
#   bash scripts/reproduce.sh backbone      # Table 11        (GraphSAGE / GAT on Credit)
#   bash scripts/reproduce.sh seeds10       # Table 10        (10 seeds)
#   bash scripts/reproduce.sh all
#
# Extra arguments for main.py can be passed through EXTRA, e.g. EXTRA="--device cuda:1".
set -euo pipefail

DATASETS="credit german pokec_n pokec_z"
PRETRAINS="infomax graphcl gae bgrl"
EXTRA="${EXTRA:-}"

run() { python main.py "$@" $EXTRA; }

main_table() {  # $1 = number of shots
  for d in $DATASETS; do for p in $PRETRAINS; do
    run --dataset "$d" --pretrain "$p" --shots "$1"
  done; done
}

ablation() {
  for d in $DATASETS; do for p in infomax graphcl; do
    run --dataset "$d" --pretrain "$p" --no_afr
    run --dataset "$d" --pretrain "$p" --no_amc
  done; done
  run --dataset credit --pretrain gae --no_afr          # Table 13 (probing)
  run --dataset credit --pretrain gae --no_amc
}

placement() {
  for d in $DATASETS; do for p in infomax gae; do for l in 1 2; do
    run --dataset "$d" --pretrain "$p" --amc_layers "$l"
  done; done; done
}

lambda_sweep() {
  for d in $DATASETS; do for lam in 1 2 3 4 5 6 7 8 9 10; do
    run --dataset "$d" --pretrain graphcl --lam "$lam"
  done; done
}

multiclass() {
  for d in $DATASETS; do
    run --dataset "$d" --pretrain infomax --task multiclass
  done
}

backbone() {
  for b in sage gat; do
    run --dataset credit --pretrain infomax --backbone "$b"
  done
}

seeds10() {
  for setting in "credit graphcl" "credit infomax" "pokec_n gae" "pokec_n bgrl"; do
    set -- $setting
    run --dataset "$1" --pretrain "$2" --seeds 0 1 2 3 4 5 6 7 8 9 --tag 10seeds
  done
}

case "${1:-}" in
  main)         main_table 50 ;;
  fewshot)      main_table 10 ;;
  ablation)     ablation ;;
  placement)    placement ;;
  lambda)       lambda_sweep ;;
  multiclass)   multiclass ;;
  backbone)     backbone ;;
  seeds10)      seeds10 ;;
  all)          main_table 50; main_table 10; ablation; placement; lambda_sweep; multiclass; backbone; seeds10 ;;
  *)            sed -n '2,15p' "$0"; exit 1 ;;
esac

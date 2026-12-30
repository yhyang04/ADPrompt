#!/usr/bin/env bash
# Accuracy-fairness trade-off of all methods, 50-shot.  Each row is one method under one
# pre-training strategy: accuracy and the average fairness gap (dSP + dEO) / 2, mean over ten
# runs (seeds 0-9).
#
#   bash scripts/tradeoff.sh
#
# The values are computed from the result files of the main results (scripts/main_results.sh).
# The table is saved to logs/tradeoff/tradeoff.md and the figure to logs/tradeoff/tradeoff.pdf.
source "$(dirname "$0")/common.sh"

collect tradeoff --results results/main_results --metrics test_acc fairness_gap
$PYTHON scripts/plot_tradeoff.py --results results/main_results --out logs/tradeoff/tradeoff.pdf

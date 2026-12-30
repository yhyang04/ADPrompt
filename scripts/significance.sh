#!/usr/bin/env bash
# Significance test of the main results: ADPrompt against every compared method over the 16
# dataset / pre-training settings (two-sided Wilcoxon signed-rank test on the ten-seed means).
#
#   bash scripts/significance.sh
#
# The test reads the result files of the main results in results/main_results/
# (scripts/main_results.sh regenerates the ADPrompt runs).
source "$(dirname "$0")/common.sh"

mkdir -p logs/significance
$PYTHON scripts/significance_test.py --results results/main_results | tee logs/significance/significance.md

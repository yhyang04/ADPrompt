# Shared by the experiment scripts (sourced, not executed).
#
#   run <name> <main.py arguments...>
#   run_baseline <name> <run_baseline.py arguments...>
#
# run ADPrompt / a compared method once (ten seeds unless --seeds is given) and write the result
# file to results/<name>/<run>.json and the unedited output of the run to logs/<name>/<run>.log.
# Extra arguments for every run can be passed through EXTRA, e.g. EXTRA="--device cuda:1"; the
# Python interpreter through PYTHON, e.g. PYTHON=python3.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATASETS="credit german pokec_n pokec_z"
PRETRAINS="infomax graphcl gae bgrl"

BASELINES="cls_only adv_learning graphprompt gpf gpf_plus selfpro fprompt"
EXTRA="${EXTRA:-}"
PYTHON="${PYTHON:-python}"

_run() {
  local program=$1 out=$2; shift 2
  mkdir -p "results/$out" "logs/$out"
  local tmp; tmp=$(mktemp "logs/$out/.running.XXXXXX")
  $PYTHON "$program" "$@" --out_dir "results/$out" $EXTRA 2>&1 | tee "$tmp"
  mv "$tmp" "logs/$out/$(sed -n 's/^== \(.*\) on .*/\1/p' "$tmp" | head -n 1).log"
}
run() { _run main.py "$@"; }
run_baseline() { _run run_baseline.py "$@"; }

# collect <name> <collect_results.py arguments...>: print a table and save it to logs/<name>/<name>.md
collect() {
  local out=$1; shift
  mkdir -p "logs/$out"
  $PYTHON scripts/collect_results.py "$@" | tee "logs/$out/$out.md"
}

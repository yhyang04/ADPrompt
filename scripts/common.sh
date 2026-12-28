# Shared by the experiment scripts (sourced, not executed).
#
#   run <name> <main.py arguments...>
#
# runs ADPrompt once (ten seeds unless --seeds is given) and writes the result file to
# results/<name>/<run>.json and the unedited output of the run to logs/<name>/<run>.log.
# Extra arguments for every run can be passed through EXTRA, e.g. EXTRA="--device cuda:1".
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATASETS="credit german pokec_n pokec_z"
PRETRAINS="infomax graphcl gae bgrl"
EXTRA="${EXTRA:-}"

run() {
  local out=$1; shift
  mkdir -p "results/$out" "logs/$out"
  local tmp="logs/$out/.running.$$"
  python main.py "$@" --out_dir "results/$out" $EXTRA 2>&1 | tee "$tmp"
  mv "$tmp" "logs/$out/$(sed -n 's/^== \(.*\) on .*/\1/p' "$tmp" | head -n 1).log"
}

# collect <name> <collect_results.py arguments...>: print a table and save it to logs/<name>/<name>.md
collect() {
  local out=$1; shift
  mkdir -p "logs/$out"
  python scripts/collect_results.py "$@" | tee "logs/$out/$out.md"
}

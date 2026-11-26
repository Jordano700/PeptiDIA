#!/usr/bin/env bash
# Repeat the MBR and empirical-library searches with --report-decoys (resumable).
# Library test searches run 3 at a time (4 threads each), then the MBR joint
# searches one at a time (they use 10-14 threads). Finished outputs are skipped.
cd "$(dirname "$0")/../.."
run_one() {
  target=${1%%$'\t'*}; cmd=${1#*$'\t'}; dir=$(dirname "$target")
  [[ -s "$target" ]] && { echo "SKIP $target"; return 0; }
  mkdir -p "$dir"; echo "START $target $(date +%F_%T)"
  eval "$cmd" > "$dir/diann_stdout.log" 2>&1; rc=$?
  [[ -s "$target" ]] && echo "DONE $target rc=$rc $(date +%F_%T)" || echo "FAIL $target rc=$rc $(date +%F_%T)"
}
export -f run_one
python3 dev/revision/decoy_route_commands.py library | tr '\n' '\0' | xargs -0 -P 3 -I{} bash -c 'run_one "$@"' _ {}
python3 dev/revision/decoy_route_commands.py mbr | tr '\n' '\0' | xargs -0 -P 1 -I{} bash -c 'run_one "$@"' _ {}
echo "ALL DONE $(date +%F_%T)"

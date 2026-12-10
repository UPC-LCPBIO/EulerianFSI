#!/bin/bash
# Compare the dumps of two run_ab_matrix.sh output directories.
#
#   benchmarks/performance/compare_ab_matrix.sh <dumps A> <dumps B> [results.csv]
set -u
here="$(cd "$(dirname "$0")" && pwd)"
a="$1"; b="$2"; results="${3:-}"
while read -r name options; do
  case "$name" in ''|'#'*) continue ;; esac
  extra=()
  [ -n "$results" ] && extra=(--results="$results" --label="$name")
  verdict=$(julia "$here/ab_compare.jl" --mode=compare --a="$a/$name" --b="$b/$name" "${extra[@]}" | tail -1)
  printf '%-32s %s\n' "$name" "$verdict"
done < "$here/ab_matrix.txt"

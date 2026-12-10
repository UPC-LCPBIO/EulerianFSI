#!/bin/bash
# Dump every configuration of ab_matrix.txt for one source tree, one Julia
# process at a time.
#
#   benchmarks/performance/run_ab_matrix.sh <tree> <output directory>
#
# <tree> is the root of a source tree (this repository or an archived
# revision, whose benchmarks environment must be instantiated). Each
# configuration is dumped to <output directory>/<name>.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
tree="$(cd "$1" && pwd)"
out="$2"
julia_threads="${JULIA_THREADS:-1}"
while read -r name options; do
  case "$name" in ''|'#'*) continue ;; esac
  echo "=== $name"
  # shellcheck disable=SC2086
  julia -t "$julia_threads" --project="$tree/benchmarks" "$here/ab_compare.jl" --mode=dump --tree="$tree" \
      --out="$out/$name" $options 2>&1 | grep -v -E "^WARNING|^  |^Hint|^To make|^warning:"
done < "$here/ab_matrix.txt"

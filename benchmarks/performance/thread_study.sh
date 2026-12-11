#!/bin/bash
# Thread study of the steady cost per step: BLAS threads and Julia threads
# varied independently, and the aggregate throughput of independent
# single-threaded simulations run side by side.
#
#   benchmarks/performance/thread_study.sh --output=DIR [options]
#
# Options (defaults in brackets):
#   --output=DIR             directory of the CSV files and logs (required; may
#                            lie outside the repository)
#   --cases="..."            cases of profile_step.jl
#                            [homogeneous_expansion twisted_graded lid_driven_cavity open_cavity]
#   --grids="..."            grid parameters N [64 128]
#   --threads="..."          thread counts [1 2 4 8 16]
#   --steps=N                timed steps per run [10]
#   --studies="..."          any of blas julia throughput [blas julia throughput]
#   --min_available_gib=G    skip a run when less memory is available [8]
#   --julia=PATH             Julia executable [julia]
#
# Every run is one process started with explicit settings: `julia -t n`
# (Julia threads), OPENBLAS_NUM_THREADS and --blas_threads (BLAS threads),
# and --gcthreads equal to the Julia threads. Nothing is derived from the
# number of processors of the machine. The baseline of every study is one
# Julia thread and one BLAS thread.
#
# - blas:        julia -t 1, BLAS threads in --threads;
# - julia:       julia -t n, BLAS threads 1 (the solver has no threaded loops;
#                this measures the garbage collector and the runtime);
# - throughput:  k simultaneous processes with julia -t 1 and 1 BLAS thread,
#                k in --threads. The aggregate throughput is k divided by the
#                time per step of each process. Before k processes start, k
#                times the peak memory measured in the single-process run of
#                the same case and grid must be available.
#
# A launcher prefix for every Julia process (for example a NUMA binding) can
# be given in the environment variable LAUNCHER; it is empty by default.
# The benchmarks environment must be instantiated first:
#   julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
set -u
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"

output=""
cases="homogeneous_expansion twisted_graded lid_driven_cavity open_cavity"
grids="64 128"
threads="1 2 4 8 16"
steps=10
studies="blas julia throughput"
min_available_gib=8
julia="julia"
for argument in "$@"; do
  case "$argument" in
    --output=*) output="${argument#*=}" ;;
    --cases=*) cases="${argument#*=}" ;;
    --grids=*) grids="${argument#*=}" ;;
    --threads=*) threads="${argument#*=}" ;;
    --steps=*) steps="${argument#*=}" ;;
    --studies=*) studies="${argument#*=}" ;;
    --min_available_gib=*) min_available_gib="${argument#*=}" ;;
    --julia=*) julia="${argument#*=}" ;;
    *) echo "unknown option $argument" >&2; exit 2 ;;
  esac
done
[ -n "$output" ] || { echo "--output is required" >&2; exit 2; }
mkdir -p "$output/logs"
log="$output/thread_study.log"
launcher=(${LAUNCHER:-})

available_mib() { awk '/^MemAvailable:/ { print int($2 / 1024) }' /proc/meminfo; }

# Peak memory (MiB) of the single-process run of a case and grid, from the CSV.
peak_mib() {
  awk -F, -v c="$1" -v n="$2" '
    NR == 1 { for (k = 1; k <= NF; k++) col[$k] = k; next }
    $col["case"] == c && $col["N"] == n && $col["julia_threads"] == 1 && $col["blas_threads"] == 1 {
      peak = $col["peak_rss_mib"] }
    END { if (peak != "") print int(peak + 0.5) }' "$output/single.csv" 2>/dev/null
}

# One run of profile_step.jl: <csv> <julia threads> <blas threads> <case> <N> <label>
run_case() {
  local csv="$1" jt="$2" bt="$3" case="$4" n="$5" label="$6"
  local available
  available=$(available_mib)
  if [ "$available" -lt $((min_available_gib * 1024)) ]; then
    echo "SKIP $label: ${available} MiB available" | tee -a "$log"
    return 1
  fi
  echo "RUN  $label (${available} MiB available)" | tee -a "$log"
  OPENBLAS_NUM_THREADS="$bt" "${launcher[@]}" "$julia" -t "$jt" --gcthreads="$jt" --startup-file=no \
      --project="$root/benchmarks" "$here/profile_step.jl" --case="$case" --N="$n" --steps="$steps" \
      --blas_threads="$bt" --label="$label" --results="$csv" > "$output/logs/$label.log" 2>&1
}

for case in $cases; do
  for n in $grids; do
    # Single-threaded baseline (also the memory estimate of the throughput study).
    run_case "$output/single.csv" 1 1 "$case" "$n" "single_${case}_N${n}" || continue
    for study in $studies; do
      for k in $threads; do
        [ "$k" -eq 1 ] && continue
        case "$study" in
          blas) run_case "$output/blas.csv" 1 "$k" "$case" "$n" "blas${k}_${case}_N${n}" ;;
          julia) run_case "$output/julia.csv" "$k" 1 "$case" "$n" "julia${k}_${case}_N${n}" ;;
          throughput)
            peak=$(peak_mib "$case" "$n")
            need=$(( k * ${peak:-0} * 12 / 10 ))
            available=$(available_mib)
            if [ -z "$peak" ] || [ "$available" -lt "$need" ] || \
               [ "$available" -lt $((min_available_gib * 1024)) ]; then
              echo "SKIP throughput$k ${case} N=$n: needs ${need} MiB, ${available} MiB available" | tee -a "$log"
              continue
            fi
            echo "RUN  throughput$k ${case} N=$n (${available} MiB available)" | tee -a "$log"
            for i in $(seq 1 "$k"); do
              label="throughput${k}_${i}_${case}_N${n}"
              OPENBLAS_NUM_THREADS=1 "${launcher[@]}" "$julia" -t 1 --gcthreads=1 --startup-file=no \
                  --project="$root/benchmarks" "$here/profile_step.jl" --case="$case" --N="$n" --steps="$steps" \
                  --blas_threads=1 --label="$label" --results="$output/throughput_parts/$label.csv" \
                  > "$output/logs/$label.log" 2>&1 &
            done
            wait
            ;;
        esac
      done
    done
  done
done

# Gather the rows of the simultaneous processes into one file.
if [ -d "$output/throughput_parts" ]; then
  first=1
  for part in "$output"/throughput_parts/*.csv; do
    if [ "$first" -eq 1 ]; then cat "$part"; first=0; else tail -n +2 "$part"; fi
  done > "$output/throughput.csv"
fi
echo "done: $output" | tee -a "$log"

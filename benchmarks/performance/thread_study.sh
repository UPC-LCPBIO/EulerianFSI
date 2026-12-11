#!/bin/bash
# Thread study of the steady cost per step: BLAS threads and Julia threads
# varied independently, and the aggregate throughput of independent
# single-threaded simulations run side by side.
#
#   benchmarks/performance/thread_study.sh --output=DIR --max_cpus=N [options]
#
# Options (defaults in brackets):
#   --output=DIR             directory of the CSV files and logs (required; may
#                            lie outside the repository)
#   --max_cpus=N             CPUs the study may use (required; never derived
#                            from the machine). A run that needs more CPUs than
#                            N (k BLAS threads, k Julia threads or k processes)
#                            is skipped and recorded.
#   --cpu_list=LIST          CPUs the processes are bound to with taskset, in
#                            its list format (e.g. 0-15 or 0,2,4,6); at most N
#                            of them are used. Without it no binding is made.
#   --cases="..."            cases of profile_step.jl
#                            [homogeneous_expansion twisted_graded lid_driven_cavity open_cavity]
#   --grids="..."            grid parameters N [64 128]
#   --threads="..."          thread counts [1 2 4 8 16]
#   --steps=N                timed steps per run [10]
#   --studies="..."          any of blas julia throughput [blas julia throughput]
#   --solver_options="..."   solver options passed to every run, as options of
#                            profile_step.jl: --closed_saddle_solver=bordered|pinned,
#                            --factorization_reuse=full|numeric|none,
#                            --equal_viscosity=harmonic|constant, --release_after=n
#                            [none: the defaults of the cases]
#   --min_available_gib=G    skip a run when less memory is available [8]
#   --max_total_memory_gib=G limit on the memory of the simultaneous processes
#                            of a throughput run, estimated as k times 1.2 times
#                            the peak of the single run [none: only the
#                            available memory limits it]
#   --memory_floor_gib=G     while processes run, stop them all when the
#                            available memory falls below G [2]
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
#                time per step of each process. With --cpu_list, process i is
#                bound to the i-th CPU of the list. Before k processes start,
#                the estimate above must fit in the available memory (and in
#                --max_total_memory_gib).
#
# Failures: every process's exit status is recorded in status.csv (label,
# exit status, outcome: ok, failed, stopped_memory or skipped_*). A failed
# single run skips the other studies of its case and grid. The rows of a
# throughput run are gathered into throughput.csv only if all its processes
# succeeded (otherwise they are moved to throughput_incomplete/). The script
# exits with status 1 if any run failed or was stopped, 0 otherwise; skipped
# runs are recorded but are not failures.
#
# A launcher prefix for every Julia process (for example a NUMA binding) can
# be given in the environment variable LAUNCHER; it is empty by default.
# The benchmarks environment must be instantiated first:
#   julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
set -u
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"

output=""
max_cpus=""
cpu_list=""
cases="homogeneous_expansion twisted_graded lid_driven_cavity open_cavity"
grids="64 128"
threads="1 2 4 8 16"
steps=10
studies="blas julia throughput"
solver_options=""
min_available_gib=8
max_total_memory_gib=""
memory_floor_gib=2
julia="julia"
for argument in "$@"; do
  case "$argument" in
    --output=*) output="${argument#*=}" ;;
    --max_cpus=*) max_cpus="${argument#*=}" ;;
    --cpu_list=*) cpu_list="${argument#*=}" ;;
    --cases=*) cases="${argument#*=}" ;;
    --grids=*) grids="${argument#*=}" ;;
    --threads=*) threads="${argument#*=}" ;;
    --steps=*) steps="${argument#*=}" ;;
    --studies=*) studies="${argument#*=}" ;;
    --solver_options=*) solver_options="${argument#*=}" ;;
    --min_available_gib=*) min_available_gib="${argument#*=}" ;;
    --max_total_memory_gib=*) max_total_memory_gib="${argument#*=}" ;;
    --memory_floor_gib=*) memory_floor_gib="${argument#*=}" ;;
    --julia=*) julia="${argument#*=}" ;;
    *) echo "unknown option $argument" >&2; exit 2 ;;
  esac
done
fail() { echo "$1" >&2; exit 2; }
[ -n "$output" ] || fail "--output is required"
[[ "$max_cpus" =~ ^[1-9][0-9]*$ ]] || fail "--max_cpus=N (a positive integer) is required"
for value in $threads $steps $min_available_gib $memory_floor_gib $max_total_memory_gib; do
  [[ "$value" =~ ^[0-9]+$ ]] || fail "not a nonnegative integer: $value"
done
for study in $studies; do
  case "$study" in blas|julia|throughput) ;; *) fail "unknown study $study" ;; esac
done
# Only the solver options of the cases and the cache option are passed on.
solver_arguments=()
for item in $solver_options; do
  case "$item" in
    --closed_saddle_solver=bordered|--closed_saddle_solver=pinned) ;;
    --factorization_reuse=full|--factorization_reuse=numeric|--factorization_reuse=none) ;;
    --equal_viscosity=harmonic|--equal_viscosity=constant) ;;
    --release_after=[0-9]*) ;;
    *) fail "unsupported solver option $item" ;;
  esac
  solver_arguments+=("$item")
done
cpus=()
if [ -n "$cpu_list" ]; then
  command -v taskset > /dev/null || fail "--cpu_list needs taskset, which was not found"
  # Expand the list (single CPUs and ranges a-b, comma separated).
  for part in ${cpu_list//,/ }; do
    if [[ "$part" =~ ^([0-9]+)-([0-9]+)$ ]]; then
      for ((c = BASH_REMATCH[1]; c <= BASH_REMATCH[2]; c++)); do cpus+=("$c"); done
    elif [[ "$part" =~ ^[0-9]+$ ]]; then
      cpus+=("$part")
    else
      fail "cannot read --cpu_list=$cpu_list"
    fi
  done
  [ "${#cpus[@]}" -ge 1 ] || fail "--cpu_list is empty"
  [ "${#cpus[@]}" -lt "$max_cpus" ] && max_cpus="${#cpus[@]}"
  cpus=("${cpus[@]:0:max_cpus}")
fi
mkdir -p "$output/logs" "$output/throughput_parts"
log="$output/thread_study.log"
status_csv="$output/status.csv"
[ -f "$status_csv" ] || echo "label,exit_status,outcome" > "$status_csv"
launcher=(${LAUNCHER:-})
failures=0

available_mib() { awk '/^MemAvailable:/ { print int($2 / 1024) }' /proc/meminfo; }
record() { echo "$1,$2,$3" >> "$status_csv"; }

# The study's settings, for the record.
{
  echo "started: $(date -Iseconds)"
  echo "arguments: $*"
  echo "max_cpus: $max_cpus; cpus: ${cpus[*]:-not bound}; solver_options: ${solver_options:-defaults}"
  echo "memory: min_available_gib $min_available_gib, max_total_memory_gib ${max_total_memory_gib:-none}, floor $memory_floor_gib"
  echo "launcher: ${LAUNCHER:-none}"
  echo "commit: $(git -C "$root" rev-parse HEAD 2> /dev/null || echo unknown)"
  echo "julia: $("$julia" --version 2> /dev/null || echo unknown)"
} >> "$log"

# Starts one Julia process in the background and sets `started_pid`:
# <csv> <julia threads> <blas threads> <case> <N> <label> <first CPU position>.
# With --cpu_list the process is bound to max(julia, blas threads) CPUs of the
# list from the given position.
started_pid=""
start_run() {
  local csv="$1" jt="$2" bt="$3" case="$4" n="$5" label="$6" first="$7"
  local bind=()
  if [ "${#cpus[@]}" -gt 0 ]; then
    local width=$(( jt > bt ? jt : bt ))
    bind=(taskset -c "$(IFS=,; echo "${cpus[*]:first:width}")")
  fi
  OPENBLAS_NUM_THREADS="$bt" ${launcher[@]+"${launcher[@]}"} ${bind[@]+"${bind[@]}"} \
      "$julia" -t "$jt" --gcthreads="$jt" --startup-file=no \
      --project="$root/benchmarks" "$here/profile_step.jl" --case="$case" --N="$n" --steps="$steps" \
      --blas_threads="$bt" ${solver_arguments[@]+"${solver_arguments[@]}"} --label="$label" --results="$csv" \
      > "$output/logs/$label.log" 2>&1 &
  started_pid=$!
}

# Waits for the processes in the arrays `run_pids` and `run_labels`, stopping
# all of them if the available memory falls below the floor. Records each
# exit status; returns 1 if any process failed or was stopped.
wait_all() {
  local stopped=0 k status result=0 pid running
  while :; do
    running=0
    for pid in "${run_pids[@]}"; do kill -0 "$pid" 2> /dev/null && running=1; done
    [ "$running" -eq 0 ] && break
    if [ "$stopped" -eq 0 ] && [ "$(available_mib)" -lt $((memory_floor_gib * 1024)) ]; then
      echo "STOP ${run_labels[*]}: available memory below ${memory_floor_gib} GiB" | tee -a "$log"
      for pid in "${run_pids[@]}"; do kill "$pid" 2> /dev/null; done
      stopped=1
    fi
    sleep 2
  done
  for k in "${!run_pids[@]}"; do
    wait "${run_pids[$k]}"
    status=$?
    if [ "$stopped" -eq 1 ]; then
      record "${run_labels[$k]}" "$status" "stopped_memory"; result=1
    elif [ "$status" -ne 0 ]; then
      record "${run_labels[$k]}" "$status" "failed"; result=1
      echo "FAIL ${run_labels[$k]}: exit status $status (see logs/${run_labels[$k]}.log)" | tee -a "$log"
    else
      record "${run_labels[$k]}" 0 "ok"
    fi
  done
  [ "$result" -eq 0 ] || failures=$((failures + 1))
  return "$result"
}

# One run in its own process, after the CPU and memory checks: returns 0 if
# it succeeded, 1 if it failed, was stopped or was skipped.
run_case() {
  local csv="$1" jt="$2" bt="$3" case="$4" n="$5" label="$6"
  local available needed=$(( jt > bt ? jt : bt ))
  if [ "$needed" -gt "$max_cpus" ]; then
    echo "SKIP $label: needs $needed CPUs, --max_cpus=$max_cpus" | tee -a "$log"
    record "$label" "" "skipped_cpus"; return 1
  fi
  available=$(available_mib)
  if [ "$available" -lt $((min_available_gib * 1024)) ]; then
    echo "SKIP $label: ${available} MiB available" | tee -a "$log"
    record "$label" "" "skipped_memory"; return 1
  fi
  echo "RUN  $label (${available} MiB available)" | tee -a "$log"
  start_run "$csv" "$jt" "$bt" "$case" "$n" "$label" 0
  run_pids=("$started_pid"); run_labels=("$label")
  wait_all
}

# Peak memory (MiB) of the single-process run of a case and grid, from the CSV.
peak_mib() {
  awk -F, -v c="$1" -v n="$2" '
    NR == 1 { for (k = 1; k <= NF; k++) col[$k] = k; next }
    $col["case"] == c && $col["N"] == n && $col["julia_threads"] == 1 && $col["blas_threads"] == 1 {
      peak = $col["peak_rss_mib"] }
    END { if (peak != "") print int(peak + 0.5) }' "$output/single.csv" 2>/dev/null
}

# k simultaneous single-threaded runs of a case and grid.
throughput_run() {
  local k="$1" case="$2" n="$3"
  local name="throughput${k}_${case}_N${n}" peak need available i label
  if [ "$k" -gt "$max_cpus" ]; then
    echo "SKIP $name: $k processes, --max_cpus=$max_cpus" | tee -a "$log"
    record "$name" "" "skipped_cpus"; return
  fi
  peak=$(peak_mib "$case" "$n")
  need=$(( k * ${peak:-0} * 12 / 10 ))
  available=$(available_mib)
  if [ -z "$peak" ] || [ "$available" -lt "$need" ] || [ "$available" -lt $((min_available_gib * 1024)) ]; then
    echo "SKIP $name: needs ${need} MiB, ${available} MiB available" | tee -a "$log"
    record "$name" "" "skipped_memory"; return
  fi
  if [ -n "$max_total_memory_gib" ] && [ "$need" -gt $((max_total_memory_gib * 1024)) ]; then
    echo "SKIP $name: needs ${need} MiB, --max_total_memory_gib=$max_total_memory_gib" | tee -a "$log"
    record "$name" "" "skipped_memory_limit"; return
  fi
  echo "RUN  $name (${available} MiB available, ${need} MiB estimated)" | tee -a "$log"
  rm -f "$output"/throughput_parts/"${name}"_*.csv
  run_pids=(); run_labels=()
  for i in $(seq 1 "$k"); do
    label="throughput${k}_${i}_${case}_N${n}"
    start_run "$output/throughput_parts/${name}_${i}.csv" 1 1 "$case" "$n" "$label" $((i - 1))
    run_pids+=("$started_pid"); run_labels+=("$label")
  done
  if wait_all; then
    record "$name" 0 "ok"
  else
    mkdir -p "$output/throughput_incomplete"
    mv "$output"/throughput_parts/"${name}"_*.csv "$output/throughput_incomplete/" 2> /dev/null
    record "$name" 1 "incomplete"
  fi
}

for case in $cases; do
  for n in $grids; do
    # Single-threaded baseline (also the memory estimate of the throughput study).
    if ! run_case "$output/single.csv" 1 1 "$case" "$n" "single_${case}_N${n}"; then
      echo "SKIP the studies of ${case} N=$n: no single-threaded baseline" | tee -a "$log"
      continue
    fi
    for study in $studies; do
      for k in $threads; do
        [ "$k" -eq 1 ] && continue
        case "$study" in
          blas) run_case "$output/blas.csv" 1 "$k" "$case" "$n" "blas${k}_${case}_N${n}" ;;
          julia) run_case "$output/julia.csv" "$k" 1 "$case" "$n" "julia${k}_${case}_N${n}" ;;
          throughput) throughput_run "$k" "$case" "$n" ;;
        esac
      done
    done
  done
done

# Gather the rows of the complete throughput runs into one file.
first=1
for part in "$output"/throughput_parts/*.csv; do
  [ -f "$part" ] || continue
  if [ "$first" -eq 1 ]; then cat "$part"; first=0; else tail -n +2 "$part"; fi
done > "$output/throughput.csv"
[ "$first" -eq 1 ] && rm -f "$output/throughput.csv"
echo "done: $output ($failures failed or stopped runs; see status.csv)" | tee -a "$log"
[ "$failures" -eq 0 ]

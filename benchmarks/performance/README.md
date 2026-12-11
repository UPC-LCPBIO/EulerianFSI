# Performance investigation

Scripts and records of the performance investigation of
`StructurePreservingPredictorCorrector`. They time, profile and compare the
benchmark cases of this directory's parent, built with each benchmark's own
builder, and write only to the directories they are given.

- `PerformanceHarness.jl`: case table, warm-up, timed stepping, sampling
  profile in exclusive categories, process memory, provenance, state dumps
  and their comparison.
- `profile_step.jl`: steady cost per step of one case (time, allocations, GC,
  memory, profile categories).
- `linear_algebra_audit.jl`: the sparse systems factorized by the scheme
  (sizes, UMFPACK fill and memory, timing, repetition of matrices between
  steps, symbolic-reuse equality).
- `umfpack_options.jl`: factorization time, fill, flops, front sizes and
  solution differences of the saddle matrix of a case under other UMFPACK
  strategies and orderings (all of which change the rounding).
- `ab_compare.jl`: state dumps of two source trees on the same step sequence
  and their bitwise comparison.
- `ab_matrix.txt`, `run_ab_matrix.sh`, `compare_ab_matrix.sh`: the set of
  configurations compared after every change of the solver (every boundary
  class, constant and variable viscosity, fluid-only, a checkpoint restart and
  runs with step rejections), dumped for one tree and compared between two.
- `step_repetition.jl`: along a run with the case's own controller, the
  repetition of the time step (bitwise), the limit of each candidate step
  (Courant number, elastic wave speed, `dt_max`) and the factorizations,
  reuses and viscous assemblies of each step.
- `closed_solver_check.jl`: the pinned closed-domain solve against the
  bordered one on driver runs of the lid-driven cavity: series and snapshot
  differences, and residuals of the saddle systems at the stored states.
- `closed_domain_solver.md`: derivation of the pinned closed-domain solve.
- `thread_study.sh`: steady cost per step with the BLAS threads and the
  Julia threads varied independently, and the aggregate throughput of
  independent single-threaded runs side by side (see below).
- `experimental/`: studies that are not used by the solver (Krylov
  solution of the saddle systems).
- `CAMPAIGN_LOG.md`: measurements, decisions and remaining work.
- `results/`: raw measurements (CSV).

Every script takes `--name=value` options. Julia threads are set with
`julia -t n`, BLAS threads with `--blas_threads` (default 1); nothing selects
the number of available processors automatically. Unknown options override
case parameters, the solver options included (`--closed_saddle_solver=pinned`,
`--factorization_reuse=none`, `--equal_viscosity=constant`; see the parent
README).

    julia -t 1 --project=benchmarks benchmarks/performance/profile_step.jl \
        --case=homogeneous_expansion --N=64 --steps=10 --profile_steps=10 \
        --results=outputs/performance/steps.csv

    julia -t 1 --project=benchmarks benchmarks/performance/linear_algebra_audit.jl \
        --case=lid_driven_cavity --N=32 --steps=3

    # A/B: dump an archived tree and this tree, then compare
    git archive <commit> | tar -x -C /path/to/baseline
    julia --project=/path/to/baseline/benchmarks -e 'using Pkg; Pkg.instantiate()'
    julia -t 1 --project=/path/to/baseline/benchmarks benchmarks/performance/ab_compare.jl \
        --mode=dump --tree=/path/to/baseline --case=open_cavity --N=32 --steps=20 --out=/tmp/ab/base
    julia -t 1 --project=benchmarks benchmarks/performance/ab_compare.jl \
        --mode=dump --case=open_cavity --N=32 --steps=20 --out=/tmp/ab/new
    julia benchmarks/performance/ab_compare.jl --mode=compare --a=/tmp/ab/base --b=/tmp/ab/new

    # The whole A/B matrix (one Julia process at a time; JULIA_THREADS, default 1)
    benchmarks/performance/run_ab_matrix.sh /path/to/baseline /tmp/ab/base
    benchmarks/performance/run_ab_matrix.sh . /tmp/ab/new
    benchmarks/performance/compare_ab_matrix.sh /tmp/ab/base /tmp/ab/new /tmp/ab/comparison.csv

Cases: `homogeneous_expansion`, `twisted_uniform`, `twisted_graded`,
`lid_driven_cavity`, `open_cavity`, `channel_pressure`, `channel_velocity`,
`kolmogorov_coupled`, `kolmogorov_fluid_only`, `kolmogorov_growing` (the
growth continuation; its build runs the precursor). The grid option `N` is `Ny`
for the channel cases.

## Thread study on a multi-core machine

`thread_study.sh` runs `profile_step.jl` one process at a time with explicit
thread settings and writes `single.csv` (one Julia thread, one BLAS thread),
`blas.csv`, `julia.csv` and `throughput.csv` to the output directory, which
may lie outside the repository:

    julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
    benchmarks/performance/thread_study.sh --output=/path/to/thread_study \
        --max_cpus=16 --grids="64 128 256" --threads="1 2 4 8 16" --steps=10

    # The same with the pinned closed-domain solve and the processes bound
    # to CPUs 0-15:
    benchmarks/performance/thread_study.sh --output=/path/to/thread_study_pinned \
        --max_cpus=16 --cpu_list=0-15 --solver_options="--closed_saddle_solver=pinned"

- BLAS threads speed up only the factorizations with large dense fronts (the
  closed cavity) and change the rounding (class 2 in `CAMPAIGN_LOG.md`).
- Julia threads speed up the manufactured data of the twisted expansion
  without changing any result; the solver itself has no threaded loops.
- For many independent runs (parameter or resolution sweeps), compare the
  throughput rows with the single-process speedups: single-threaded runs side
  by side are usually the most efficient use of the cores.

`--max_cpus` is required: a run that needs more CPUs (BLAS threads, Julia
threads or simultaneous processes) is skipped and recorded, and nothing is
derived from the number of processors. `--cpu_list` binds the processes
with `taskset` (process i of a throughput run to the i-th CPU of the list).
`--solver_options` passes solver options to every run, and the CSV rows
record them. Before every run the script checks the available memory
(`--min_available_gib`, default 8). Before k simultaneous runs it requires
1.2 k times the peak memory measured in the single run of the same case and
grid, within `--max_total_memory_gib` if given; while processes run it stops
them all if the available memory falls below `--memory_floor_gib` (default
2). Every exit status is recorded in `status.csv`; a failed single run skips
the other studies of its case and grid, incomplete throughput runs are kept
out of `throughput.csv`, and the script exits with status 1 if any run failed
or was stopped. A launcher prefix (for example a NUMA binding) can be given
in the environment variable `LAUNCHER`.

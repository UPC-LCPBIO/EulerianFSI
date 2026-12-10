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
- `CAMPAIGN_LOG.md`: measurements, decisions and remaining work.
- `results/`: raw measurements (CSV).

Every script takes `--name=value` options. Julia threads are set with
`julia -t n`, BLAS threads with `--blas_threads` (default 1); nothing selects
the number of available processors automatically. Unknown options override
case parameters.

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
`kolmogorov_coupled`, `kolmogorov_fluid_only`. The grid option `N` is `Ny`
for the channel cases.

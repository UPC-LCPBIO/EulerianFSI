# Steady-state cost of the steps of one benchmark case.
#
#   julia -t 1 --project=benchmarks benchmarks/performance/profile_step.jl \
#       --case=twisted_graded --N=64 --steps=20 --blas_threads=1 \
#       --results=outputs/performance/p0/steps.csv
#
# Options (all `--name=value`):
#   case          one of PerformanceHarness.case_names()
#   N             grid parameter (Ny for the channel cases)
#   steps         accepted steps timed after the warm-up (default 10)
#   total_steps   equal steps over [0, T] of the fixed-step cases (default 1024)
#   warmup_N      grid of the compilation warm-up (default 16; 0 skips it)
#   profile_steps further steps under the sampling profiler (default 0)
#   blas_threads  BLAS threads (default 1); Julia threads are set with `julia -t`
#   tree          source tree whose benchmarks are run (default: this repository)
#   label         free label stored with the row (default "")
#   release_after consecutive matrix changes after which a role's numeric
#                 factors are freed between solves (0: never; default: the cache's)
#   results       CSV file the row is appended to (default: none)
# Any other `--name=value` overrides a parameter of the case, the solver options
# included (`--closed_saddle_solver=pinned`, `--factorization_reuse=none`,
# `--equal_viscosity=constant`).
#
# The warm-up compiles the code paths on a small grid; the timed steps start
# from a fresh simulation of the requested grid after a full garbage
# collection. The first timed step is reported separately because it can still
# include compilation of grid-size-independent paths.

include(joinpath(@__DIR__, "PerformanceHarness.jl"))
using .PerformanceHarness
using Statistics
using Printf

const HARNESS_OPTIONS = ("release_after", "case", "N", "steps", "total_steps", "warmup_N", "profile_steps", "blas_threads",
                         "tree", "label", "results")

_scheme_field(sim, name) = hasproperty(sim.context.numerics.scheme, name) ?
    string(getproperty(sim.context.numerics.scheme, name)) : ""

function main(args)
    options, overrides = parse_options(args, HARNESS_OPTIONS)
    case = option(options, "case", "homogeneous_expansion")
    N = option(options, "N", 32)
    steps = option(options, "steps", 10)
    total_steps = option(options, "total_steps", 1024)
    warmup_N = option(options, "warmup_N", 16)
    profile_steps = option(options, "profile_steps", 0)
    tree = harness_tree(options)
    julia_threads, blas_threads = configure_threads!(options)

    memory_start = process_memory()
    warmup_seconds = warmup_N > 0 ? warm_up!(case, warmup_N; total_steps=total_steps, overrides=overrides) : NaN

    build_seconds = @elapsed (sim, T_end) = build_case(case, N; total_steps=total_steps, overrides=overrides)
    # Harness option: the number of consecutive changes after which a role's
    # numeric factors are freed between solves (0: never).
    release_after = option(options, "release_after", -1)
    if release_after >= 0 && hasproperty(sim.work.predictor_corrector.factorizations, :release_after)
        sim.work.predictor_corrector.factorizations.release_after = release_after == 0 ? typemax(Int) : release_after
    end
    memory_built = process_memory()
    # Steps already counted by the controller at the build (the precursor of
    # a continuation restored from its checkpoint); the cache is the build's.
    steps_at_build = sim.controller.steps
    run = run_steps!(sim, T_end, steps)
    memory_run = process_memory()
    taken = length(run.step_seconds)
    taken > 0 || error("no accepted step: $(run.status) $(run.message)")
    later = taken > 1 ? run.step_seconds[2:end] : run.step_seconds
    simulated = sum(run.dts)

    profile = Dict{String,Int}()
    if profile_steps > 0
        profile = categorized_profile(() -> run_steps!(sim, T_end, profile_steps; collect_garbage=false))
    end
    total_samples = max(1, sum(values(profile); init=0))

    ops = sim.context.scheme_operators
    # Counters of the factorization cache of the tree, when it has one
    # (cumulative over the warm-up-free run: timed and profiled steps).
    pc = sim.work.predictor_corrector
    cache = hasproperty(pc, :factorizations) ?
        solver_package().ClassifiedBoundaryOperators.factorization_cache_statistics(pc.factorizations) : nothing
    total_steps_run = sim.controller.steps - steps_at_build
    row = (;
        label=option(options, "label", ""), case=case, N=N, Nx=sim.metrics.Nx, Ny=sim.metrics.Ny,
        velocity_unknowns=ops.nfree, cells=length(ops.cell_volume),
        provenance_row(tree)...,
        status=String(run.status), steps=taken, rejections=run.rejections,
        dt_mean=simulated / taken, dt_min=minimum(run.dts),
        warmup_seconds=warmup_seconds, build_seconds=build_seconds,
        first_step_seconds=run.step_seconds[1], step_seconds_mean=mean(later),
        step_seconds_median=median(later), step_seconds_min=minimum(later),
        seconds_per_unit_time=run.seconds / simulated,
        bytes_per_step=run.bytes / taken, gc_fraction=run.gc_seconds / run.seconds,
        rss_start_mib=memory_start.rss_mib, rss_built_mib=memory_built.rss_mib,
        rss_end_mib=memory_run.rss_mib, peak_rss_mib=memory_run.peak_rss_mib,
        closed_saddle_solver=_scheme_field(sim, :closed_saddle_solver),
        factorization_reuse=_scheme_field(sim, :factorization_reuse),
        release_after=hasproperty(sim.work.predictor_corrector.factorizations, :release_after) ?
            sim.work.predictor_corrector.factorizations.release_after : -1,
        viscosity_model=string(nameof(typeof(sim.context.models.viscosity))),
        factorizations_per_step=cache === nothing ? NaN : cache.factorizations / total_steps_run,
        reuses_per_step=cache === nothing ? NaN : cache.reuses / total_steps_run,
        symbolic_reuses_per_step=cache === nothing ? NaN : cache.symbolic_reuses / total_steps_run,
        cached_factor_mib=cache === nothing ? NaN : cache.factor_bytes / 2^20,
        cached_matrix_mib=cache === nothing ? NaN : cache.matrix_bytes / 2^20,
        profile_samples=sum(values(profile); init=0),
        (Symbol("prof_" * replace(c, ':' => '_')) => profile_steps > 0 ? get(profile, c, 0) / total_samples : NaN
         for c in PROFILE_CATEGORIES)...,
    )
    @printf("%s N=%d: %d steps, median %.4f s/step (first %.3f s), %.3g MiB alloc/step, GC %.1f%%, peak RSS %.0f MiB\n",
            case, N, taken, row.step_seconds_median, row.first_step_seconds, row.bytes_per_step / 2^20,
            100 * row.gc_fraction, row.peak_rss_mib)
    if profile_steps > 0
        for c in PROFILE_CATEGORIES
            share = get(profile, c, 0) / total_samples
            share >= 0.005 && @printf("  %-34s %5.1f%%\n", c, 100 * share)
        end
    end
    results = get(options, "results", "")
    isempty(results) || write_csv_row(abspath(results), row)
    return row
end

if abspath(PROGRAM_FILE) == @__FILE__
    # The benchmark modules are defined at run time: load them first, then
    # enter `main` in the newest world.
    load_benchmarks!(harness_tree(first(parse_options(ARGS, HARNESS_OPTIONS))))
    Base.invokelatest(main, ARGS)
end

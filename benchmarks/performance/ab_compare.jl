# A/B comparison of two source trees on the same step sequence.
#
# Dump (run once per tree, each with its own `--project=<tree>/benchmarks`):
#
#   julia -t 1 --project=<tree>/benchmarks benchmarks/performance/ab_compare.jl --mode=dump \
#       --tree=<tree> --case=lid_driven_cavity --N=32 --steps=20 --out=outputs/performance/ab/<label>
#
# Compare two dumps:
#
#   julia benchmarks/performance/ab_compare.jl --mode=compare --a=<dump A> --b=<dump B> [--results=file.csv]
#
# A dump contains the state after `steps` accepted steps of the benchmark's
# own controller (retries included), the scheme's log tensor, the diagnostic
# pressure at the final time, and every scalar of every step report (balances,
# bounds, constraint residuals, ledgers). With `--restart_at=k` the run is
# checkpointed after k accepted steps, the checkpoint is restored into a fresh
# simulation and the run continues from there, so the dump also exercises the
# checkpoint path. Any other `--name=value` overrides a case parameter (for
# example a smaller `cfl_max` to provoke rejections).

include(joinpath(@__DIR__, "PerformanceHarness.jl"))
using .PerformanceHarness
using Printf

const HARNESS_OPTIONS = ("closed_saddle_solver", "mode", "case", "N", "steps", "total_steps", "blas_threads", "tree", "out", "a", "b",
                         "results", "restart_at", "label")

function dump_mode(options, overrides)
    case = option(options, "case", "lid_driven_cavity")
    N = option(options, "N", 32)
    steps = option(options, "steps", 10)
    total_steps = option(options, "total_steps", 1024)
    restart_at = option(options, "restart_at", 0)
    out = abspath(options["out"])
    configure_threads!(options)
    sim, T_end = build_case(case, N; total_steps=total_steps, overrides=overrides,
                            scheme_options=scheme_options(options))
    reports = Any[]
    if 0 < restart_at < steps
        first = run_steps!(sim, T_end, restart_at)
        append!(reports, first.reports)
        U = Base.invokelatest(getfield, Main, :BenchmarkUtilities)
        index = U.save_checkpoint(joinpath(out, "checkpoint"), sim; label="restart")
        sim, T_end = build_case(case, N; total_steps=total_steps, overrides=overrides,
                            scheme_options=scheme_options(options))
        U.load_checkpoint!(sim, index)
        rest = run_steps!(sim, T_end, steps - restart_at)
        append!(reports, rest.reports)
        status = rest.status
    else
        run = run_steps!(sim, T_end, steps)
        append!(reports, run.reports)
        status = run.status
    end
    E = solver_package()
    pressure = E.diagnostic_pressure(sim.state, sim.controller.t, sim.context, sim.work)
    dump_state(out, sim, reports; pressure=pressure)
    @printf("%s N=%d: %s, %d steps, %d rejections, t = %.17g -> %s\n", case, N, status, sim.controller.steps,
            sim.controller.rejections, sim.controller.t, out)
end

function compare_mode(options)
    rows = compare_dumps(options["a"], options["b"])
    all_bitwise = all(r -> r.bitwise, rows)
    for r in rows
        @printf("%-14s bitwise=%-5s max_abs=%.3e max_rel=%.3e %s\n", r.field, r.bitwise, r.max_abs, r.max_rel, r.note)
    end
    println(all_bitwise ? "ALL BITWISE IDENTICAL" : "NOT BITWISE IDENTICAL")
    results = get(options, "results", "")
    if !isempty(results)
        for r in rows
            write_csv_row(abspath(results), (; label=option(options, "label", ""), a=options["a"], b=options["b"], r...))
        end
    end
    return all_bitwise
end

function main(args)
    options, overrides = parse_options(args, HARNESS_OPTIONS)
    mode = option(options, "mode", "dump")
    mode == "dump" && return dump_mode(options, overrides)
    mode == "compare" && return compare_mode(options)
    throw(ArgumentError("mode must be dump or compare"))
end

if abspath(PROGRAM_FILE) == @__FILE__
    options = first(parse_options(ARGS, HARNESS_OPTIONS))
    option(options, "mode", "dump") == "dump" && load_benchmarks!(harness_tree(options))
    Base.invokelatest(main, ARGS)
end

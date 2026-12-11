# Repetition of the time step and of the matrices of the scheme along a run of
# a case, with the case's own step controller.
#
#   julia -t 1 --project=benchmarks benchmarks/performance/step_repetition.jl \
#       --case=channel_pressure --N=32 --steps=200 --equal_viscosity=constant \
#       --results=outputs/performance/repetition.csv --steps_out=outputs/performance/steps.csv
#
# For every accepted step it records the step, whether it equals the previous
# one bitwise, the limit of the candidate step at its start (transport
# Courant number, elastic wave speed or dt_max) and the factorizations, reuses
# and viscous assemblies the step needed. One summary row per run goes to
# `--results`, the per-step rows to `--steps_out`.
#
# Options: case, N, steps, blas_threads, label, results, steps_out (as in
# profile_step.jl); any other `--name=value` overrides a case parameter, the
# solver options included.

include(joinpath(@__DIR__, "PerformanceHarness.jl"))
using .PerformanceHarness
using Statistics
using Printf

const HARNESS_OPTIONS = ("case", "N", "steps", "total_steps", "blas_threads", "tree", "results", "steps_out", "label")

# The three limits of `select_time_step` (benchmarks/common/Runner.jl), evaluated
# with the same expressions at the current state.
function step_limits(sim)
    s = sim.settings
    rate = solver_package().transport_cfl_number(sim.state.U, sim.state.V, 1.0, sim.metrics)
    cfl = isfinite(s.cfl_target) && rate > 0 ? s.cfl_target / rate : Inf
    elastic = Inf
    if s.elastic_wave_factor > 0 && s.elastic_modulus > 0
        speed = sqrt(s.elastic_modulus * max(maximum(sim.state.phi), 0.0))
        h = min(minimum(sim.metrics.dx_c), minimum(sim.metrics.dy_c))
        speed > 0 && (elastic = s.elastic_wave_factor * h / speed)
    end
    limits = (cfl = cfl, elastic = elastic, dt_max = s.dt_max)
    active = argmin(limits)
    return (candidate = limits[active], limit = active, max_phi = maximum(sim.state.phi))
end

counters(sim) = (
    factorizations = sim.work.predictor_corrector.factorizations.factorizations_computed,
    reuses = sim.work.predictor_corrector.factorizations.reuses,
    symbolic = sim.work.predictor_corrector.factorizations.symbolic_reuses,
    viscous_assemblies = sim.work.predictor_corrector.viscous_operators.assemblies,
    viscous_hits = sim.work.predictor_corrector.viscous_operators.hits,
)

function main(args)
    options, overrides = parse_options(args, HARNESS_OPTIONS)
    configure_threads!(options)
    case = option(options, "case", "channel_pressure")
    N = option(options, "N", 32)
    steps = option(options, "steps", 100)
    warm_up!(case, 16; total_steps=option(options, "total_steps", 1024), overrides=overrides)
    sim, T_end = build_case(case, N; total_steps=option(options, "total_steps", 1024), overrides=overrides)
    rows = NamedTuple[]
    start = Ref(step_limits(sim))
    before = Ref(counters(sim))
    previous_dt = Ref(NaN)
    on_step = function (s, report, dt)
        after = counters(s)
        limits = start[]
        push!(rows, (
            step = length(rows) + 1, t = s.controller.t, dt = dt,
            dt_repeats = reinterpret(UInt64, dt) == reinterpret(UInt64, previous_dt[]),
            candidate = limits.candidate, limit = String(limits.limit), max_phi = limits.max_phi,
            factorizations = after.factorizations - before[].factorizations,
            reuses = after.reuses - before[].reuses,
            symbolic_reuses = after.symbolic - before[].symbolic,
            viscous_assemblies = after.viscous_assemblies - before[].viscous_assemblies,
        ))
        previous_dt[] = dt
        before[] = after
        start[] = step_limits(s)
        return nothing
    end
    run = run_steps!(sim, T_end, steps; on_step=on_step)
    n = length(rows)
    n > 0 || error("no accepted step: $(run.message)")
    count(f) = sum(f(r) for r in rows)
    scheme = sim.context.numerics.scheme
    summary = merge((label = option(options, "label", ""), case = case, N = N), provenance_row(harness_tree(options)), (
        closed_saddle_solver = string(scheme.closed_saddle_solver),
        factorization_reuse = string(scheme.factorization_reuse),
        viscosity_model = string(nameof(typeof(sim.context.models.viscosity))),
        steps = n, rejections = run.rejections, t_end = sim.controller.t,
        dt_min = minimum(r.dt for r in rows), dt_max = maximum(r.dt for r in rows),
        dt_repeat_fraction = count(r -> r.dt_repeats) / max(n - 1, 1),
        limited_by_cfl = count(r -> r.limit == "cfl") / n,
        limited_by_elastic = count(r -> r.limit == "elastic") / n,
        limited_by_dt_max = count(r -> r.limit == "dt_max") / n,
        factorizations_per_step = count(r -> r.factorizations) / n,
        reuses_per_step = count(r -> r.reuses) / n,
        symbolic_reuses_per_step = count(r -> r.symbolic_reuses) / n,
        viscous_assemblies_per_step = count(r -> r.viscous_assemblies) / n,
        step_seconds_median = median(run.step_seconds),
        step_seconds_mean = mean(run.step_seconds),
        bytes_per_step = run.bytes / n,
    ))
    haskey(options, "results") && write_csv_row(options["results"], summary)
    if haskey(options, "steps_out")
        for r in rows
            write_csv_row(options["steps_out"], merge((label = option(options, "label", ""), case = case, N = N), r))
        end
    end
    @printf("%s N=%d (%s, %s): %d steps; dt repeated bitwise in %.0f%% of steps; limits: cfl %.0f%%, elastic %.0f%%, dt_max %.0f%%; %.2f factorizations, %.2f reuses, %.2f viscous assemblies per step; median %.4f s/step\n",
            case, N, summary.viscosity_model, summary.closed_saddle_solver, n, 100summary.dt_repeat_fraction,
            100summary.limited_by_cfl, 100summary.limited_by_elastic, 100summary.limited_by_dt_max,
            summary.factorizations_per_step, summary.reuses_per_step, summary.viscous_assemblies_per_step,
            summary.step_seconds_median)
end

if abspath(PROGRAM_FILE) == @__FILE__
    load_benchmarks!(harness_tree(first(parse_options(ARGS, HARNESS_OPTIONS))))
    Base.invokelatest(main, ARGS)
end

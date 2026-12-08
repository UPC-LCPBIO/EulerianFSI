# Elastic disk in a lid-driven cavity: a closed domain without growth.
#
#   julia --project=scripts/benchmarks/growth scripts/benchmarks/growth/run_lid_driven_cavity.jl \
#         [--mode=smoke|run|temporal] [--name=value ...]
#
# from the repository root.
#
# - run:      one configuration (--configuration=impulsive|smooth, --solid=true|false)
#             on N x N cells to T, with a time series every series_interval and
#             field snapshots at output_times;
# - temporal: the smooth lid on temporal_N x temporal_N cells to temporal_T with
#             temporal_steps equal steps, against the semi-discrete reference
#             computed with reference_substeps RK4 substeps (and checked against
#             half as many); the observed ratios are computed from the errors;
# - smoke:    the temporal study on 8 x 8 cells to 0.25, then both lid
#             configurations on 16 x 16 cells to 0.5.
#
# The impulsive lid is the literature configuration and the smooth lid the
# verification configuration (see lid_driven_cavity_parameters). Outputs
# (manifests, tables and snapshots) go under output_directory. No comparison
# with published results is made, and no temporal order is inferred for the
# impulsive lid.

include(joinpath(@__DIR__, "src", "GrowthBenchmarks.jl"))
using .GrowthBenchmarks
using EulerianFSI
using Printf

function option_from(args, name, default)
    for a in args
        startswith(a, "--$name=") && return String(split(a, "=", limit=2)[2])
    end
    return default
end

const INTERVAL_KEYS = ("max_constraint", "max_gauge_multiplier", "max_phase_defect", "max_complement_defect",
                       "max_mixture_defect", "max_resource_defect", "max_mixture_outflow", "max_phase_outflow")

new_interval() = Dict{String,Float64}(k => 0.0 for k in INTERVAL_KEYS)

function track!(interval, report)
    L = report.ledger
    bump!(key, value) = (interval[key] = max(interval[key], value))
    bump!("max_constraint", max(report.constraint_linf, report.provisional_constraint_linf))
    bump!("max_gauge_multiplier", maximum(abs, L.gauge_multiplier))
    bump!("max_phase_defect", abs(report.phase_balance_defect))
    bump!("max_complement_defect", abs(report.complement_balance_defect))
    bump!("max_mixture_defect", abs(report.mixture_balance_defect))
    bump!("max_resource_defect", abs(report.resource_balance_defect))
    bump!("max_mixture_outflow", maximum(abs, L.mixture_outflow))
    bump!("max_phase_outflow", maximum(abs, L.phase_outflow))
    return interval
end

function snapshot(directory, sim)
    s = sim.state
    t = sim.controller.t
    pressure = diagnostic_pressure(s, t, sim.context, sim.work)
    write_field_snapshot(directory, @sprintf("t%08.4f", t),
                         Dict("phi" => s.phi, "resource" => s.resource, "U" => s.U, "V" => s.V, "sigma_xx" => s.sigma_xx,
                              "sigma_yy" => s.sigma_yy, "sigma_xy" => s.sigma_xy, "pressure" => pressure);
                         metadata=Dict("time" => float_bits(t)))
end

function run_configuration(p, directory)
    sim, init = build_lid_driven_cavity(p)
    label = @sprintf("%s_%s_N%d", p["configuration"], p["solid"] ? "disk" : "fluid", p["N"])
    subdirectory = joinpath(directory, label)
    mkpath(subdirectory)
    @printf("%s: Re = %g, Ca = %g, N = %d, T = %g; initial constraint %.2e, indicator quadrature error %.2e\n",
            label, p["Re"], p["Ca"], p["N"], p["T"], init.constraint_linf, init.quadrature_error)
    phase0 = cell_integral(sim.state.phi, sim.metrics)
    resource0 = cell_integral(sim.state.resource, sim.metrics)
    table = CSVTable(joinpath(subdirectory, "series.csv"), CAVITY_SERIES_COLUMNS)
    interval = new_interval()
    totals = new_interval()
    write_row!(table, cavity_series_row(sim, interval))
    T = p["T"]
    outputs = sort(filter(t -> 0 <= t <= T + 1e-12, p["output_times"]))
    !isempty(outputs) && outputs[1] == 0 && snapshot(joinpath(subdirectory, "snapshots"), sim)
    series = collect(p["series_interval"]:p["series_interval"]:T)
    targets = sort(unique(vcat(series, filter(>(0), outputs), [T])))
    status, message = :completed, ""
    elapsed = @elapsed for target in targets
        target <= sim.controller.t && continue
        status, message = advance!(sim, target; on_step=(s, r, dt) -> (track!(interval, r); track!(totals, r)))
        write_row!(table, cavity_series_row(sim, interval))
        interval = new_interval()
        any(t -> abs(t - sim.controller.t) <= 1e-12, outputs) && snapshot(joinpath(subdirectory, "snapshots"), sim)
        status === :completed || break
    end
    close_table!(table)
    final = cavity_series_row(sim, totals)
    @printf("  %s at t = %.4f after %d steps (%d rejections, %.1f s)\n", status, sim.controller.t,
            sim.controller.steps, sim.controller.rejections, elapsed)
    isempty(message) || println("  stopped: ", message)
    @printf("  centroid (%.4f, %.4f), circularity %.4f, wall distance %.4f, phi in [%.3e, %.6f]\n",
            final["centroid_x"], final["centroid_y"], final["circularity"], final["minimum_wall_distance"],
            final["phi_min"], final["phi_max"])
    @printf("  r_max %.3f, stored min eigenvalue %.3e, det error %.2e, non-SPD %d, max |p| %.3f, <p> %.1e\n",
            final["r_max"], final["stored_minimum_eigenvalue"], final["stored_maximum_abs_determinant_error"],
            final["non_spd_cells"], final["pressure_max"], final["pressure_weighted_mean"])
    @printf("  over the run: constraint %.2e, gauge %.2e, defects phase %.2e complement %.2e mixture %.2e resource %.2e, outflow mixture %.1e phase %.1e\n",
            totals["max_constraint"], totals["max_gauge_multiplier"], totals["max_phase_defect"],
            totals["max_complement_defect"], totals["max_mixture_defect"], totals["max_resource_defect"],
            totals["max_mixture_outflow"], totals["max_phase_outflow"])
    @printf("  phase integral change %.2e, resource integral change %.2e\n",
            final["phase_integral"] - phase0, final["resource_integral"] - resource0)
    summary = Dict{String,Any}("status" => String(status), "message" => message, "final_time" => sim.controller.t,
                               "steps" => sim.controller.steps, "rejections" => sim.controller.rejections,
                               "wall_seconds" => elapsed, "initial_constraint" => init.constraint_linf,
                               "quadrature_error" => init.quadrature_error)
    for (k, v) in totals
        summary[k] = v
    end
    write_run_manifest(joinpath(subdirectory, "manifest.toml"), p; extra=Dict("summary" => summary))
    return sim, status
end

ratio_of(e) = [k == 1 ? NaN : e[k - 1] / e[k] for k in eachindex(e)]

function run_temporal(p, directory; N=p["temporal_N"], T=p["temporal_T"], steps=Int.(p["temporal_steps"]),
                      substeps=p["reference_substeps"])
    p["configuration"] == "smooth" || throw(ArgumentError("The temporal study uses the smooth lid."))
    subdirectory = joinpath(directory, @sprintf("temporal_N%d", N))
    mkpath(subdirectory)
    sim0, init = build_lid_driven_cavity(p; N=N, settings=cavity_fixed_steps(T, steps[1]))
    z0 = semidiscrete_state(sim0)
    reference_seconds = @elapsed reference = semidiscrete_reference(sim0.context, z0, 0.0, T; substeps=substeps)
    coarse = semidiscrete_reference(sim0.context, z0, 0.0, T; substeps=substeps ÷ 2)
    change = maximum(maximum(abs, getfield(reference, f) .- getfield(coarse, f)) for f in fieldnames(SemidiscreteState))
    pressure_change = maximum(abs, semidiscrete_pressure(sim0.context, reference, T) .-
                                   semidiscrete_pressure(sim0.context, coarse, T))
    reference_pressure = semidiscrete_pressure(sim0.context, reference, T)
    @printf("Temporal study: smooth lid, N = %d, T = %g; reference with %d substeps (%.1f s), change against %d: state %.2e, pressure %.2e; reference <p>_W %.1e\n",
            N, T, substeps, reference_seconds, substeps ÷ 2, change, pressure_change,
            cell_integral(reference_pressure, sim0.metrics))
    keys = ["phi", "psi", "resource", "U", "V", "sigma", "pressure", "state"]
    columns = vcat(["N", "steps", "dt", "status", "wall_seconds", "theta_max", "max_constraint"], keys,
                   ["pressure_mean"], [k * "_ratio" for k in keys], ["reference_substeps", "reference_change",
                   "reference_pressure_change"])
    rows = Dict{String,Any}[]
    for m in steps
        sim, _ = build_lid_driven_cavity(p; N=N, settings=cavity_fixed_steps(T, m))
        result = run_fixed_steps!(sim, T)
        result.status === :completed || println("  steps = $m: ", result.status, " ", result.message)
        errors = cavity_semidiscrete_errors(sim, reference)
        row = Dict{String,Any}("N" => N, "steps" => m, "dt" => T / m, "status" => String(result.status),
                               "wall_seconds" => result.wall_seconds, "theta_max" => result.stats["theta_max"],
                               "max_constraint" => result.stats["constraint"], "pressure_mean" => errors.pressure_mean,
                               "reference_substeps" => substeps, "reference_change" => change,
                               "reference_pressure_change" => pressure_change)
        for k in keys
            row[k] = getfield(errors, Symbol(k))
        end
        push!(rows, row)
    end
    for k in keys
        r = ratio_of([row[k] for row in rows])
        for (j, row) in enumerate(rows)
            row[k * "_ratio"] = r[j]
        end
    end
    table = CSVTable(joinpath(subdirectory, "errors.csv"), columns)
    for row in rows
        write_row!(table, row)
        @printf("  steps %4d  dt %.5f  state %.3e (%.3f)  sigma %.3e (%.3f)  pressure %.3e (%.3f)  U %.3e  psi %.3e  <p> %.1e\n",
                row["steps"], row["dt"], row["state"], row["state_ratio"], row["sigma"], row["sigma_ratio"],
                row["pressure"], row["pressure_ratio"], row["U"], row["psi"], row["pressure_mean"])
    end
    close_table!(table)
    write_run_manifest(joinpath(subdirectory, "manifest.toml"), p;
                       extra=Dict("temporal" => Dict("N" => N, "T" => T, "steps" => steps, "reference_substeps" => substeps,
                                                     "reference_change" => change,
                                                     "reference_pressure_change" => pressure_change)))
    return rows
end

function main(args)
    p = lid_driven_cavity_parameters()
    mode = option_from(args, "mode", "smoke")
    mode in ("smoke", "run", "temporal") || throw(ArgumentError("Unknown mode $mode."))
    mode != "run" && (p["configuration"] = "smooth")
    apply_overrides!(p, filter(a -> !startswith(a, "--mode="), args))
    directory = joinpath(repository_root(), p["output_directory"], mode)
    mkpath(directory)
    if mode == "run"
        run_configuration(p, directory)
    elseif mode == "temporal"
        run_temporal(p, directory)
    else
        run_temporal(p, directory; N=8, T=0.25, steps=[8, 16, 32], substeps=512)
        for configuration in ("impulsive", "smooth")
            q = deepcopy(p)
            q["configuration"] = configuration
            q["N"] = 16
            q["T"] = 0.5
            q["output_times"] = [0.0, 0.5]
            run_configuration(q, directory)
        end
    end
end

main(ARGS)

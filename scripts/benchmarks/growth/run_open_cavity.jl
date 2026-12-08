# Elastic disk growing in a lid-driven cavity with an aperture in its bottom
# side: a partially open domain with growth.
#
#   julia --project=scripts/benchmarks/growth scripts/benchmarks/growth/run_open_cavity.jl \
#         [--mode=smoke|run|temporal] [--name=value ...]
#
# from the repository root.
#
# - run:      one configuration (--configuration=control|growing|faster) on
#             N x N cells to T, with a time series every series_interval and
#             field snapshots at output_times;
# - temporal: temporal_N x temporal_N cells to temporal_T with temporal_steps
#             equal steps, against the semi-discrete reference computed with
#             reference_substeps RK4 substeps (and checked against half as
#             many); the observed ratios are computed from the errors, and the
#             joins of the transport (sign changes of face velocities, at the
#             aperture and elsewhere, and changes of limiter branch) are
#             counted along the run with the most steps;
# - smoke:    the temporal study on 8 x 8 cells to 0.25 with the ramp
#             0.125, then the three configurations on 16 x 16 cells to 0.5.
#
# This is a verification configuration (see open_cavity_parameters); no
# physical calibration is claimed. Outputs (manifests, tables and snapshots)
# go under output_directory.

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

const INTERVAL_KEYS = ("max_constraint", "max_phase_defect", "max_complement_defect", "max_mixture_defect",
                       "max_resource_defect", "max_mixture_outflow", "max_phase_outflow", "max_theta")

new_interval() = Dict{String,Float64}(k => 0.0 for k in INTERVAL_KEYS)

function track!(interval, report)
    L = report.ledger
    bump!(key, value) = (interval[key] = max(interval[key], value))
    bump!("max_constraint", max(report.constraint_linf, report.provisional_constraint_linf))
    bump!("max_phase_defect", abs(report.phase_balance_defect))
    bump!("max_complement_defect", abs(report.complement_balance_defect))
    bump!("max_mixture_defect", abs(report.mixture_balance_defect))
    bump!("max_resource_defect", abs(report.resource_balance_defect))
    bump!("max_mixture_outflow", maximum(abs, L.mixture_outflow))
    bump!("max_phase_outflow", maximum(abs, L.phase_outflow))
    bump!("max_theta", report.theta)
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
    sim, init = build_open_cavity(p)
    label = @sprintf("%s_N%d", p["configuration"], p["N"])
    subdirectory = joinpath(directory, label)
    mkpath(subdirectory)
    @printf("%s: Da_g = %g, Re = %g, Ca = %g, N = %d, T = %g\n", label, open_cavity_growth_rate(p), p["Re"], p["Ca"],
            p["N"], p["T"])
    @printf("  initialization: constraint %.2e, |u0|_M %.3e, aperture outflow %.6e, integrated growth %.6e, quadrature %.1e\n",
            init.constraint_linf, init.correction_norm, init.aperture_outflow, init.growth_integral, init.quadrature_error)
    phase0 = cell_integral(sim.state.phi, sim.metrics)
    resource0 = cell_integral(sim.state.resource, sim.metrics)
    table = CSVTable(joinpath(subdirectory, "series.csv"), OPEN_CAVITY_SERIES_COLUMNS)
    interval = new_interval()
    totals = new_interval()
    write_row!(table, open_cavity_series_row(sim, interval))
    T = p["T"]
    outputs = sort(filter(t -> 0 <= t <= T + 1e-12, p["output_times"]))
    !isempty(outputs) && outputs[1] == 0 && snapshot(joinpath(subdirectory, "snapshots"), sim)
    series = collect(p["series_interval"]:p["series_interval"]:T)
    targets = sort(unique(vcat(series, filter(>(0), outputs), [T], [p["lid_ramp_time"]])))
    filter!(t -> t <= T, targets)
    inflow_steps = 0
    aperture_switches = 0
    previous = transport_branch_signature(sim)
    on_step = function (s, r, dt)
        track!(interval, r)
        track!(totals, r)
        current = transport_branch_signature(s)
        aperture_switches += count_branch_changes(previous, current).aperture
        inflow_steps += any(>(0), current.aperture)
        previous = current
    end
    status, message = :completed, ""
    elapsed = @elapsed for target in targets
        target <= sim.controller.t && continue
        status, message = advance!(sim, target; on_step=on_step)
        write_row!(table, open_cavity_series_row(sim, interval))
        interval = new_interval()
        any(t -> abs(t - sim.controller.t) <= 1e-12, outputs) && snapshot(joinpath(subdirectory, "snapshots"), sim)
        status === :completed || break
    end
    close_table!(table)
    final = open_cavity_series_row(sim, totals)
    ledger = sim.ledger
    @printf("  %s at t = %.4f after %d steps (%d rejections, %.1f s)\n", status, sim.controller.t,
            sim.controller.steps, sim.controller.rejections, elapsed)
    isempty(message) || println("  stopped: ", message)
    @printf("  volume %.6f (initial %.6f), centroid (%.4f, %.4f), circularity %.4f, phi in [%.3e, %.6f], c_min %.4f\n",
            final["volume"], phase0, final["centroid_x"], final["centroid_y"], final["circularity"],
            final["phi_min"], final["phi_max"], final["resource_min"])
    @printf("  r_max %.3f, stored min eigenvalue %.3e, det error %.2e, non-SPD %d, max |p| %.3f\n",
            final["r_max"], final["stored_minimum_eigenvalue"], final["stored_maximum_abs_determinant_error"],
            final["non_spd_cells"], final["pressure_max"])
    @printf("  aperture: outflow %.6e = growth %.6e at the end; %d steps with inflow on some face, %d face sign changes\n",
            final["aperture_outflow"], final["growth_integral"], inflow_steps, aperture_switches)
    @printf("  over the run: constraint %.2e, defects phase %.2e complement %.2e mixture %.2e resource %.2e, max theta %.3f\n",
            totals["max_constraint"], totals["max_phase_defect"], totals["max_complement_defect"],
            totals["max_mixture_defect"], totals["max_resource_defect"], totals["max_theta"])
    @printf("  accumulated: mixture production %.6e outflow %.6e; phase change %.6e = production %.6e - outflow %.6e\n",
            ledger["mixture_production"], ledger["mixture_outflow"], ledger["phase_change"],
            ledger["phase_production"], ledger["phase_outflow"])
    @printf("  resource change %.6e, consumption %.6e, advective outflow %.6e, diffusive wall %.6e, aperture %.6e\n",
            final["resource_integral"] - resource0, ledger["resource_consumption"], ledger["resource_advective_outflow"],
            ledger["resource_diffusive_wall"], ledger["resource_diffusive_outlet"])
    summary = Dict{String,Any}("status" => String(status), "message" => message, "final_time" => sim.controller.t,
                               "steps" => sim.controller.steps, "rejections" => sim.controller.rejections,
                               "wall_seconds" => elapsed, "initial_constraint" => init.constraint_linf,
                               "initial_correction_norm" => init.correction_norm,
                               "quadrature_error" => init.quadrature_error, "inflow_steps" => inflow_steps,
                               "aperture_sign_changes" => aperture_switches)
    for (k, v) in totals
        summary[k] = v
    end
    for (k, v) in ledger
        summary["ledger_" * k] = v
    end
    write_run_manifest(joinpath(subdirectory, "manifest.toml"), p; extra=Dict("summary" => summary))
    return sim, status
end

ratio_of(e) = [k == 1 ? NaN : e[k - 1] / e[k] for k in eachindex(e)]

function run_temporal(p, directory; N=p["temporal_N"], T=p["temporal_T"], steps=Int.(p["temporal_steps"]),
                      substeps=p["reference_substeps"])
    ramp = p["lid_ramp_time"]
    for m in vcat(steps, [substeps, substeps ÷ 2])
        k = ramp / (T / m)
        (ramp >= T || abs(k - round(k)) <= 1e-9) || throw(ArgumentError(
            "The ramp time $ramp must be a step endpoint of every run (steps = $m)."
        ))
    end
    subdirectory = joinpath(directory, @sprintf("temporal_%s_N%d", p["configuration"], N))
    mkpath(subdirectory)
    sim0, init = build_open_cavity(p; N=N, settings=cavity_fixed_steps(T, steps[1]))
    z0 = semidiscrete_state(sim0)
    reference_seconds = @elapsed reference = semidiscrete_reference(sim0.context, z0, 0.0, T; substeps=substeps)
    coarse = semidiscrete_reference(sim0.context, z0, 0.0, T; substeps=substeps ÷ 2)
    change = maximum(maximum(abs, getfield(reference, f) .- getfield(coarse, f)) for f in fieldnames(SemidiscreteState))
    pressure_change = maximum(abs, semidiscrete_pressure(sim0.context, reference, T) .-
                                   semidiscrete_pressure(sim0.context, coarse, T))
    @printf("Temporal study: %s (Da_g = %g), N = %d, T = %g, ramp %g; reference with %d substeps (%.1f s), change against %d: state %.2e, pressure %.2e\n",
            p["configuration"], open_cavity_growth_rate(p), N, T, ramp, substeps, reference_seconds, substeps ÷ 2,
            change, pressure_change)
    keys = ["phi", "psi", "resource", "U", "V", "sigma", "pressure", "state"]
    columns = vcat(["N", "steps", "dt", "status", "wall_seconds", "theta_max", "max_constraint"], keys,
                   [k * "_ratio" for k in keys], ["reference_substeps", "reference_change", "reference_pressure_change"])
    rows = Dict{String,Any}[]
    joins = (aperture = 0, faces = 0, limiter = 0, aperture_steps = 0, face_steps = 0, limiter_steps = 0)
    for m in steps
        sim, _ = build_open_cavity(p; N=N, settings=cavity_fixed_steps(T, m))
        counting = m == maximum(steps)
        previous = transport_branch_signature(sim)
        on_step = function (s, r, dt)
            counting || return nothing
            current = transport_branch_signature(s)
            c = count_branch_changes(previous, current)
            joins = (aperture = joins.aperture + c.aperture, faces = joins.faces + c.faces,
                     limiter = joins.limiter + c.limiter, aperture_steps = joins.aperture_steps + (c.aperture > 0),
                     face_steps = joins.face_steps + (c.faces > 0), limiter_steps = joins.limiter_steps + (c.limiter > 0))
            previous = current
            return nothing
        end
        stats = Dict("theta_max" => 0.0, "constraint" => 0.0)
        elapsed = @elapsed status, message = advance!(sim, T; on_step=function (s, r, dt)
            stats["theta_max"] = max(stats["theta_max"], r.theta)
            stats["constraint"] = max(stats["constraint"], r.constraint_linf, r.provisional_constraint_linf)
            on_step(s, r, dt)
        end)
        status === :completed || println("  steps = $m: ", status, " ", message)
        errors = cavity_semidiscrete_errors(sim, reference)
        row = Dict{String,Any}("N" => N, "steps" => m, "dt" => T / m, "status" => String(status),
                               "wall_seconds" => elapsed, "theta_max" => stats["theta_max"],
                               "max_constraint" => stats["constraint"], "reference_substeps" => substeps,
                               "reference_change" => change, "reference_pressure_change" => pressure_change)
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
        @printf("  steps %4d  dt %.5f  state %.3e (%.3f)  sigma %.3e (%.3f)  pressure %.3e (%.3f)  U %.3e  psi %.3e  phi %.3e  c %.3e  theta %.2f\n",
                row["steps"], row["dt"], row["state"], row["state_ratio"], row["sigma"], row["sigma_ratio"],
                row["pressure"], row["pressure_ratio"], row["U"], row["psi"], row["phi"], row["resource"], row["theta_max"])
    end
    close_table!(table)
    @printf("  joins along %d steps: aperture face sign changes %d (in %d steps), face sign changes %d (in %d steps), limiter branch changes %d (in %d steps)\n",
            maximum(steps), joins.aperture, joins.aperture_steps, joins.faces, joins.face_steps, joins.limiter,
            joins.limiter_steps)
    write_run_manifest(joinpath(subdirectory, "manifest.toml"), p;
                       extra=Dict("temporal" => Dict("N" => N, "T" => T, "steps" => steps, "reference_substeps" => substeps,
                                                     "reference_change" => change,
                                                     "reference_pressure_change" => pressure_change,
                                                     "joins" => Dict(String(k) => v for (k, v) in pairs(joins)))))
    return rows, joins
end

function main(args)
    p = open_cavity_parameters()
    mode = option_from(args, "mode", "smoke")
    mode in ("smoke", "run", "temporal") || throw(ArgumentError("Unknown mode $mode."))
    apply_overrides!(p, filter(a -> !startswith(a, "--mode="), args))
    directory = joinpath(repository_root(), p["output_directory"], mode)
    mkpath(directory)
    if mode == "run"
        run_configuration(p, directory)
    elseif mode == "temporal"
        run_temporal(p, directory)
    else
        q = deepcopy(p)
        q["lid_ramp_time"] = 0.125
        run_temporal(q, directory; N=8, T=0.25, steps=[8, 16, 32], substeps=512)
        for configuration in ("control", "growing", "faster")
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

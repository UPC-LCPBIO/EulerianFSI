# Two colonies growing in a channel driven by a pressure difference or by a
# prescribed inflow: a partially open domain with an inlet at x = 0 and an
# outlet at x = 4.
#
#   julia --project=scripts/benchmarks/growth scripts/benchmarks/growth/run_channel_obstruction.jl \
#         [--mode=smoke|run|continue] [--checkpoint=path] [--name=value ...]
#
# from the repository root.
#
# - run:      one configuration (--configuration=empty|control|growing) on
#             4 Ny x Ny cells until T or a stop rule (see
#             channel_obstruction_parameters), with a time series every
#             series_interval, field snapshots and a checkpoint every
#             output_interval, and the brackets of the obstruction levels
#             reached;
# - continue: the same from --checkpoint=path (written by run, with the same
#             parameters);
# - smoke:    the three configurations on 64 x 16 cells to 0.5, and the
#             empty channel on 128 x 32 cells to 0.25, with the drive of the
#             parameters (--drive=pressure, the default, or velocity).
#
# The default T is the ceiling of the protocol, not a prediction of a closing
# time; complete obstruction is outside the model (a diffuse one-domain
# model, not a contact model), and runs stop when the fluid gap is no longer
# resolved. Outputs (manifests, tables, snapshots, checkpoints) go under
# output_directory.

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
                       "max_resource_defect", "max_theta")

new_interval() = Dict{String,Float64}(k => 0.0 for k in INTERVAL_KEYS)

function track!(interval, report)
    bump!(key, value) = (interval[key] = max(interval[key], value))
    bump!("max_constraint", max(report.constraint_linf, report.provisional_constraint_linf))
    bump!("max_phase_defect", abs(report.phase_balance_defect))
    bump!("max_complement_defect", abs(report.complement_balance_defect))
    bump!("max_mixture_defect", abs(report.mixture_balance_defect))
    bump!("max_resource_defect", abs(report.resource_balance_defect))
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

function run_configuration(p, directory; checkpoint="")
    sim, init = build_channel_obstruction(p)
    restarted = !isempty(checkpoint)
    restarted && load_checkpoint!(sim, checkpoint)
    label = @sprintf("%s_%s_Ny%d", p["drive"], p["configuration"], p["Ny"])
    subdirectory = joinpath(directory, label)
    mkpath(subdirectory)
    Ny = p["Ny"]
    @printf("%s: Da_g = %g, Re = %g, Ca = %g, Pe = %g, %d x %d cells, T = %g%s\n", label,
            channel_obstruction_growth_rate(p), p["Re"], p["Ca"], p["Pe"], 4Ny, Ny, p["T"],
            restarted ? @sprintf(", continued from t = %.4f", sim.controller.t) : "")
    @printf("  initialization: constraint %.2e, projection change |du|_M %.3e, Q_in %.6f, Q_out %.6f, Q_out - Q_in %.3e = int G %.3e\n",
            init.constraint_linf, init.projection_change_mass_norm, init.inflow, init.outflow,
            init.outflow - init.inflow, init.growth_integral)
    @printf("  colonies: gap %.4f, transition width %.4f, A_min %.4f, symmetry defect %.1e, phi next to the ends %.1e, quadrature %.1e\n",
            init.gap, init.transition_width, init.minimum_area, init.symmetry_defect, init.end_phi, init.quadrature_error)
    area0 = init.minimum_area
    table = CSVTable(joinpath(subdirectory, restarted ? @sprintf("series_from_t%.4f.csv", sim.controller.t) : "series.csv"),
                     CHANNEL_OBSTRUCTION_SERIES_COLUMNS)
    interval, totals = new_interval(), new_interval()
    write_row!(table, channel_obstruction_series_row(sim, interval, area0))
    T = p["T"]
    t_start = sim.controller.t
    outputs = collect(0.0:p["output_interval"]:T)
    series = collect(p["series_interval"]:p["series_interval"]:T)
    targets = filter(t -> t_start < t <= T, sort(unique(vcat(series, outputs, [T]))))
    restarted || snapshot(joinpath(subdirectory, "snapshots"), sim)
    times, reduction = [sim.controller.t], [1 - channel_obstruction_metrics(sim).minimum_area / area0]
    reversals = 0
    previous_inlet = sign.(sim.state.U[1, :])
    on_step = function (s, r, dt)
        track!(interval, r)
        track!(totals, r)
        m = channel_obstruction_metrics(s)
        push!(times, s.controller.t)
        push!(reduction, 1 - m.minimum_area / area0)
        current = sign.(s.state.U[1, :])
        reversals += count(current .!= previous_inlet)
        previous_inlet = current
    end
    stop = (s, r) -> channel_obstruction_stop(s, init.transition_width)
    status, message = :completed, ""
    elapsed = @elapsed for target in targets
        status, message = advance!(sim, target; on_step=on_step, stop=stop)
        write_row!(table, channel_obstruction_series_row(sim, interval, area0))
        interval = new_interval()
        at_output = any(t -> abs(t - sim.controller.t) <= 1e-12, outputs)
        if at_output || status !== :completed
            snapshot(joinpath(subdirectory, "snapshots"), sim)
            save_checkpoint(joinpath(subdirectory, "checkpoints"), sim; label=@sprintf("t%08.4f", sim.controller.t))
        end
        status === :completed || break
    end
    close_table!(table)
    events = obstruction_event_brackets(times, reduction, p["obstruction_levels"])
    final = channel_obstruction_series_row(sim, totals, area0)
    ledger = sim.ledger
    @printf("  %s at t = %.4f after %d steps (%d rejections, %.1f s)\n", status, sim.controller.t,
            sim.controller.steps, sim.controller.rejections, elapsed)
    isempty(message) || println("  stopped: ", message)
    @printf("  A_min %.4f at x = %.3f, reduction %.4f, gap %.4f, width %.4f; phi in [%.2e, %.6f], c_min %.4f\n",
            final["minimum_area"], final["minimum_area_x"], final["reduction"], final["gap"], final["transition_width"],
            final["phi_min"], final["phi_max"], final["resource_min"])
    @printf("  Q_in %.6f, Q_out %.6f, sections x = %s: %s; inlet face sign changes %d\n", final["inflow"],
            final["outflow"], join(p["sections"], ", "),
            join([@sprintf("%.6f", final["section_$k"]) for k in 1:min(3, length(p["sections"]))], ", "), reversals)
    @printf("  r_max %.3f, stored min eigenvalue %.3e, det error %.2e, non-SPD %d, max |p| %.3f\n",
            final["r_max"], final["stored_minimum_eigenvalue"], final["stored_maximum_abs_determinant_error"],
            final["non_spd_cells"], final["pressure_max"])
    @printf("  over the run: constraint %.2e, defects phase %.2e complement %.2e mixture %.2e resource %.2e, max theta %.3f\n",
            totals["max_constraint"], totals["max_phase_defect"], totals["max_complement_defect"],
            totals["max_mixture_defect"], totals["max_resource_defect"], totals["max_theta"])
    @printf("  accumulated: mixture production %.6e outflow %.6e; phase change %.6e = production %.6e - outflow %.6e\n",
            ledger["mixture_production"], ledger["mixture_outflow"], ledger["phase_change"],
            ledger["phase_production"], ledger["phase_outflow"])
    for e in events
        @printf("  obstruction %.2f reached between t = %.4f (O = %.4f) and t = %.4f (O = %.4f); interpolated t = %.4f\n",
                e["level"], e["t_before"], e["O_before"], e["t_after"], e["O_after"], e["t_interpolated"])
    end
    summary = Dict{String,Any}("status" => String(status), "message" => message, "final_time" => sim.controller.t,
                               "steps" => sim.controller.steps, "rejections" => sim.controller.rejections,
                               "wall_seconds" => elapsed, "initial_constraint" => init.constraint_linf,
                               "initial_projection_change" => init.projection_change_mass_norm,
                               "initial_gap" => init.gap, "initial_transition_width" => init.transition_width,
                               "initial_minimum_area" => init.minimum_area,
                               "initial_symmetry_defect" => init.symmetry_defect,
                               "quadrature_error" => init.quadrature_error, "inlet_sign_changes" => reversals,
                               "continued_from" => checkpoint)
    for (k, v) in totals
        summary[k] = v
    end
    for (k, v) in ledger
        summary["ledger_" * k] = v
    end
    extra = Dict{String,Any}("summary" => summary)
    isempty(events) || (extra["obstruction_events"] = Dict(@sprintf("O%.2f", e["level"]) => e for e in events))
    write_run_manifest(joinpath(subdirectory, "manifest.toml"), p; extra=extra)
    return sim, status
end

function main(args)
    p = channel_obstruction_parameters()
    mode = option_from(args, "mode", "smoke")
    mode in ("smoke", "run", "continue") || throw(ArgumentError("Unknown mode $mode."))
    apply_overrides!(p, filter(a -> !startswith(a, "--mode=") && !startswith(a, "--checkpoint="), args))
    directory = joinpath(repository_root(), p["output_directory"], mode)
    mkpath(directory)
    if mode == "run"
        run_configuration(p, directory)
    elseif mode == "continue"
        checkpoint = option_from(args, "checkpoint", "")
        isempty(checkpoint) && throw(ArgumentError("--checkpoint=path is required in continue mode."))
        run_configuration(p, directory; checkpoint=checkpoint)
    else
        for (configuration, Ny, T) in (("empty", 16, 0.5), ("control", 16, 0.5), ("growing", 16, 0.5),
                                       ("empty", 32, 0.25))
            q = deepcopy(p)
            q["configuration"] = configuration
            q["Ny"] = Ny
            q["T"] = T
            q["output_interval"] = T
            run_configuration(q, directory)
        end
    end
end

main(ARGS)

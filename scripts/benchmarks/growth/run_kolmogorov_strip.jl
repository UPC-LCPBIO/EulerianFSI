# Growing body in Kolmogorov-type flow on the open x-periodic strip.
#
#   julia --project=scripts/benchmarks/growth scripts/benchmarks/growth/run_kolmogorov_strip.jl \
#         [--mode=smoke|precursor|continue|laminar] [--precursor_model=coupled|fluid_only] [--name=value ...]
#
# from the repository root.
#
# - smoke:     precursor to precursor_T, checkpoint, then the three controls
#              (none, elastic, growing) for continuation_T from that checkpoint;
# - precursor: the precursor and its checkpoint only;
# - continue:  one control (--control) from --checkpoint=path;
# - laminar:   spatial convergence of the laminar flow (no perturbation, no
#              solid) at laminar_grids to laminar_T.
#
# The precursor uses the complete scheme (precursor_model=coupled), or its
# fluid-only configuration (precursor_model=fluid_only), which gives the same
# velocity and resource without the passive log tensor of the fluid; the
# outputs of a fluid-only precursor and of its continuations go to a
# directory with the suffix _fluid_only.
#
# Outputs (manifests, time series, checkpoints and field snapshots) go under
# output_directory. The smoke defaults are far below the resolutions and
# windows of a development study, and no flow regime is inferred from them.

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

"""Advance to `T_end` writing a series row every `series_interval`; returns (status, message)."""
function run_segment!(sim, p, T_end, table; stop=(s, r) -> nothing, snapshots=nothing)
    last_report = Ref{Any}(nothing)
    interval = p["series_interval"]
    snapshot_next = snapshots === nothing ? Inf : sim.controller.t
    while sim.controller.t < T_end
        target = min(T_end, sim.controller.t + interval)
        status, message = advance!(sim, target; on_step=(s, r, dt) -> (last_report[] = r), stop=stop)
        write_row!(table, kolmogorov_series_row(sim, p, last_report[]))
        if snapshots !== nothing && sim.controller.t >= snapshot_next - 1e-12
            s = sim.state
            label = @sprintf("t%09.4f", sim.controller.t)
            write_field_snapshot(snapshots, label, Dict("phi" => s.phi, "resource" => s.resource, "U" => s.U,
                                 "V" => s.V, "sigma_xx" => s.sigma_xx, "sigma_yy" => s.sigma_yy, "sigma_xy" => s.sigma_xy);
                                 metadata=Dict("time" => float_bits(sim.controller.t)))
            snapshot_next += p["snapshot_interval"]
        end
        status === :completed || return status, message
    end
    return :completed, ""
end

function run_precursor(p, directory)
    sim, init = build_kolmogorov_precursor(p)
    @printf("Precursor (%s): N = %d, Re = %g, n = %d; initial constraint %.2e, projection change %.2e\n",
            p["precursor_model"], p["N"], p["Re"], p["n"], init.constraint_linf, init.projection_change_max)
    table = CSVTable(joinpath(directory, "precursor_series.csv"), KOLMOGOROV_SERIES_COLUMNS)
    write_row!(table, kolmogorov_series_row(sim, p, nothing))
    elapsed = @elapsed status, message = run_segment!(sim, p, p["precursor_T"], table; stop=precursor_monitor)
    close_table!(table)
    row = kolmogorov_series_row(sim, p, nothing)
    @printf("  %s at t = %.4f after %d steps (%d rejections, %.1f s): KE %.5f, enstrophy %.4f, r_max %.3e, stored min eigenvalue %.3e, non-SPD %d\n",
            status, sim.controller.t, sim.controller.steps, sim.controller.rejections, elapsed, row.kinetic_energy,
            row.enstrophy, row.r_max, row.stored_minimum_eigenvalue, row.non_spd_cells)
    isempty(message) || println("  stopped: ", message)
    status === :completed || return nothing
    checkpoint = save_checkpoint(joinpath(directory, "checkpoint"), sim; label="precursor",
                                 extra=Dict("insertion_time" => float_bits(sim.controller.t)))
    println("  checkpoint: ", relpath(checkpoint, repository_root()))
    return checkpoint
end

function run_control(p, checkpoint, directory)
    control = p["control"]
    sim = build_kolmogorov_continuation(p, checkpoint)
    t_s = sim.controller.t
    subdirectory = joinpath(directory, "control_$(control)")
    mkpath(subdirectory)
    insertion = Dict{String,Any}("control" => control, "insertion_time" => t_s)
    if control != "none"
        record = insert_solid!(sim, p)
        for (k, v) in pairs(record)
            insertion[String(k)] = v
        end
        @printf("  %-8s insertion at t = %.4f: correction M-norm %.3e (velocity %.3e), max %.3e (velocity %.3e), constraint %.2e\n",
                control, t_s, record.correction_mass_norm, record.velocity_mass_norm, record.correction_max,
                record.velocity_max, record.constraint_linf)
    end
    write_run_manifest(joinpath(subdirectory, "manifest.toml"), p; extra=Dict("insertion" => insertion,
                       "checkpoint" => relpath(checkpoint, repository_root())))
    table = CSVTable(joinpath(subdirectory, "series.csv"), KOLMOGOROV_SERIES_COLUMNS)
    write_row!(table, kolmogorov_series_row(sim, p, nothing))
    elapsed = @elapsed status, message = run_segment!(sim, p, t_s + p["continuation_T"], table;
                                                      snapshots=joinpath(subdirectory, "fields"))
    close_table!(table)
    row = kolmogorov_series_row(sim, p, nothing)
    L = sim.ledger
    flux = L["resource_source"] - L["resource_consumption"] - L["resource_advective_outflow"] -
           L["resource_diffusive_wall"] - L["resource_diffusive_outlet"]
    @printf("  %-8s %s at t = %.4f (%d steps, %d rejections, %.1f s): volume %.5f, growth %.3e, KE %.5f, r_max %.3e, max elastic stress %.3e\n",
            control, status, sim.controller.t, L["accepted_steps"], sim.controller.rejections, elapsed,
            row.phase_volume, row.growth_integral, row.kinetic_energy, row.r_max, row.max_elastic_stress)
    @printf("           ledgers since insertion: phase change %.3e = production %.3e - outflow %.3e (defect %.1e); resource change %.3e (defect %.1e)\n",
            L["phase_change"], L["phase_production"], L["phase_outflow"],
            L["phase_change"] - (L["phase_production"] - L["phase_outflow"]), L["resource_change"],
            L["resource_change"] - flux)
    isempty(message) || println("  stopped: ", message)
end

function run_laminar(p, directory)
    columns = ["N", "steps", "rejections", "time", "U_error", "V_error", "pressure_max", "kinetic_energy"]
    table = CSVTable(joinpath(directory, "laminar.csv"), columns)
    errors = Float64[]
    for N in Int.(p["laminar_grids"])
        q = deepcopy(p)
        q["N"] = N
        sim, _ = build_kolmogorov_precursor(q; perturbation=0.0)
        status, message = advance!(sim, p["laminar_T"])
        Ul, Vl = kolmogorov_laminar_face_means(sim.grid, p["n"])
        e = (U = maximum(abs, sim.state.U .- Ul), V = maximum(abs, sim.state.V .- Vl))
        pressure = diagnostic_pressure(sim.state, sim.controller.t, sim.context, sim.work)
        write_row!(table, (N = N, steps = sim.controller.steps, rejections = sim.controller.rejections,
                           time = sim.controller.t, U_error = e.U, V_error = e.V, pressure_max = maximum(abs, pressure),
                           kinetic_energy = kinetic_energy(sim.state.U, sim.state.V, sim.context)))
        push!(errors, max(e.U, e.V))
        @printf("N = %3d  %s  t = %.3f  steps %d  |U - U_lam| %.3e  |V| %.3e  max |p| %.3e%s\n", N, status,
                sim.controller.t, sim.controller.steps, e.U, e.V, maximum(abs, pressure),
                length(errors) > 1 ? @sprintf("  ratio %.3f", errors[end - 1] / errors[end]) : "")
    end
    close_table!(table)
end

function main(args)
    p = kolmogorov_parameters()
    p["mode"] = option_from(args, "mode", "smoke")
    apply_overrides!(p, filter(a -> !startswith(a, "--checkpoint="), args))
    suffix = p["precursor_model"] == "fluid_only" ? "_fluid_only" : ""
    directory = joinpath(repository_root(), p["output_directory"], @sprintf("Re%g_N%d%s", p["Re"], p["N"], suffix))
    mkpath(directory)
    mode = p["mode"]
    if mode == "laminar"
        write_run_manifest(joinpath(directory, "laminar_manifest.toml"), p)
        run_laminar(p, directory)
    elseif mode in ("smoke", "precursor")
        write_run_manifest(joinpath(directory, "precursor_manifest.toml"), precursor_parameters(p);
                           extra=Dict("precursor_T" => p["precursor_T"]))
        checkpoint = run_precursor(p, directory)
        checkpoint === nothing && return
        if mode == "smoke"
            for control in ("none", "elastic", "growing")
                q = deepcopy(p)
                q["control"] = control
                run_control(q, checkpoint, directory)
            end
        end
    elseif mode == "continue"
        checkpoint = option_from(args, "checkpoint", "")
        isempty(checkpoint) && throw(ArgumentError("--checkpoint=path is required in continue mode."))
        run_control(p, checkpoint, directory)
    else
        throw(ArgumentError("Unknown mode $mode."))
    end
end

main(ARGS)

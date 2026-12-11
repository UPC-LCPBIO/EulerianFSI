# ==============================================================================
# Lid-driven cavity: an elastic disk in a closed cavity, without growth
# ==============================================================================
#
# The unit cavity [0, 1]^2 is closed (ClosedDomainBoundaryData): no-slip walls,
# and a lid y = 1 moving with tangential speed. A disk of radius 0.2 centred
# at (0.6, 0.5), at rest and unstrained at t = 0, is carried by the flow; the
# nutrient is passive (uniform, no flux, no consumption). Two lids:
#
#   --configuration=impulsive   unit speed from t = 0 at every lid vertex, the
#                               corners included: the setting of Sugiyama et
#                               al. (2011), J. Comput. Phys. 230, 596-627
#   --configuration=smooth      speed L(x) R(t), L = 16 x^2 (1 - x)^2,
#                               R = 1 - exp(-(t/tau)^2): the verification lid
#
# --solid=false gives the pure-fluid control (phi = 0).
#
# Usage, from the repository root:
#
#   julia --project=benchmarks benchmarks/lid_driven_cavity/run.jl
#   julia --project=benchmarks benchmarks/lid_driven_cavity/run.jl --mode=run --N=64 --Re=100 --Ca=10 --T=8.2
#   julia --project=benchmarks benchmarks/lid_driven_cavity/run.jl --mode=temporal --temporal_N=32
#
# Studies (--mode):
#
#   run       one configuration (--configuration, --solid) on N x N cells to T,
#             with a time series every series_interval and field snapshots at
#             output_times
#   temporal  the smooth lid on temporal_N x temporal_N cells to temporal_T with
#             temporal_steps equal steps, against the semi-discrete reference
#             computed with reference_substeps RK4 substeps (checked against half
#             as many); sets configuration = smooth before the overrides
#   smoke     the temporal study (smooth lid) on 8 x 8 cells to 0.25 with 8, 16
#             and 32 steps and 512 substeps, then both lids on 16 x 16 cells to
#             0.5: it sets N, T, output_times, temporal_N, temporal_T,
#             temporal_steps and reference_substeps itself
#
# Outputs: output_directory/<study>/<run>/ with manifest.toml, series.csv or
# errors.csv, and field snapshots. No comparison with published results is
# made, and no temporal order is inferred for the impulsive lid.

isdefined(@__MODULE__, :BenchmarkUtilities) ||
    include(joinpath(@__DIR__, "..", "common", "BenchmarkUtilities.jl"))

module LidDrivenCavityBenchmark

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

using ..BenchmarkUtilities
using EulerianFSI
using Printf

export lid_driven_cavity_parameters, cavity_lid_velocity, build_lid_driven_cavity

# ==============================================================================
# 1. Physical parameters
# ==============================================================================

physical_parameters() = Pair{String,Any}[
    "configuration" => "impulsive",  # lid: impulsive | smooth
    "solid" => true,                 # false: the pure-fluid control (phi = 0)
    "Re" => 100.0,                   # Reynolds number: fluid viscosity 1/Re
    "Ca" => 10.0,                    # Cauchy number: elastic modulus 1/Ca
    "Lambda_mu" => 1.0,              # solid-to-fluid viscosity ratio (harmonic mean)
    "Pe" => 100.0,                   # Peclet number of the passive nutrient
    "lid_speed" => 1.0,              # speed of the lid
    "tau" => 0.25,                   # time scale of the smooth lid R(t) = 1 - exp(-(t/tau)^2)
    "radius" => 0.2,                 # disk of radius `radius` centred at (center_x, center_y)
    "center_x" => 0.6,
    "center_y" => 0.5,
]

# ==============================================================================
# 2. Numerical parameters
# ==============================================================================

numerical_parameters() = Pair{String,Any}[
    # Mesh
    "N" => 32,                       # N x N cells
    "width_cells" => 4.0,            # full width of the diffuse interface of the disk, in cells
    # Phase field and scheme
    "delta_normal" => 0.01,          # UWCDI regularization of the interface normal
    "cfl_max" => 1.0,                # admissible transport Courant number of the scheme
    # Time integration (run study)
    "T" => 8.2,                      # final time
    "dt_max" => 0.01,                # largest step
    "cfl_target" => 0.2,             # transport Courant number of the step selection
    "elastic_wave_factor" => 0.2,    # step <= factor h/c_e with the solid (c_e the elastic wave speed)
    # Temporal study (smooth lid, equal steps)
    "temporal_N" => 16,
    "temporal_T" => 0.5,
    "temporal_steps" => [32.0, 64.0, 128.0, 256.0],
    "reference_substeps" => 2048,    # RK4 substeps of the semi-discrete reference
    # Output (relative to the repository root)
    "output_times" => [0.0, 1.17, 2.34, 3.52, 4.69, 5.86, 7.03, 8.20],   # field snapshots (comparison times)
    "series_interval" => 0.05,       # time between rows of the time series
    "output_directory" => "outputs/benchmarks/growth/lid_driven_cavity",
]

raw"""
Parameters of the cavity `[0, 1]^2` with an elastic disk and no growth
(sections 1 and 2). Two lid configurations are kept apart:

- `configuration = impulsive`: the setting of the lid-driven cavity test of
  Sugiyama et al. (2011), with the values of the repository's four-stage
  driver `legacy/run_sugiyama_lid_driven_cavity.jl`: `Re = 100`, elastic
  modulus `1/Ca = 0.1`, solid viscosity equal to the fluid viscosity
  (`Lambda_mu = 1`), a disk of radius `0.2` centred at `(0.6, 0.5)`, at rest
  and unstrained at `t = 0`, and the comparison times `output_times`. The lid
  moves with unit speed from `t = 0`; the number `lid_speed` is taken at
  every vertex of the lid, the two corners included. This lid is
  discontinuous at `t = 0`, outside the smoothness assumptions of the
  temporal analysis: no order is claimed for it. The interface is a diffuse
  indicator of full width `width_cells * h`, and the digitized reference
  curve in `data/benchmarks` has no documented provenance, so no quantitative
  reproduction of the published results is claimed.
- `configuration = smooth`: the lid speed `lid_speed * L(x) R(t)` with
  `L(x) = 16 x^2 (1 - x)^2`, which vanishes with its derivative at the
  corners, and `R(t) = 1 - exp(-(t/tau)^2)`, infinitely differentiable with
  `R(0) = R'(0) = 0`. It is used for the fixed-grid temporal verification
  against the semi-discrete reference (`temporal_*` parameters).

`solid = false` gives the pure-fluid control (`phi = 0`). The resource is
passive: uniform, with zero diffusive flux on every wall and no consumption.
"""
lid_driven_cavity_parameters() =
    CaseParameters("lid_driven_cavity", 1, vcat(physical_parameters(), numerical_parameters(),
                        solver_option_parameters(equal_viscosity=true)))

# ==============================================================================
# 3. Computational domain and mesh
# ==============================================================================

"""The unit cavity on a uniform `N x N` grid, not periodic: `(grid, metrics)`."""
function cavity_grid(N::Integer)
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=false, periodic_y=false)
    return grid, metrics
end

# ==============================================================================
# 4. Initial conditions
# ==============================================================================

"""Signed distance to the circle of the disk, positive inside."""
disk_distance(p::CaseParameters) = (x, y) -> disk_signed_distance(x, y, (p["center_x"], p["center_y"]), p["radius"])

"""Full width of the diffuse interface on `N x N` cells."""
interface_width(p::CaseParameters, N::Integer) = p["width_cells"] / N

"""
Initial state: the cell means of the compact profile of the disk (zero for
`solid = false`), `B = I`, `c = 1` and the fluid at rest, which is compatible.
"""
function cavity_initial_state(p::CaseParameters, grid)
    N = grid.Nx
    phi = p["solid"] ? phase_cell_averages(disk_distance(p), grid; width=interface_width(p, N)) : zeros(N, N)
    return FSIState(zeros(N + 1, N), zeros(N, N + 1), phi, ones(N, N), ones(N, N), ones(N, N), zeros(N, N))
end

# ==============================================================================
# 5. Boundary conditions
# ==============================================================================

"""
The lid datum of `ClosedDomainBoundaryData` for the configuration of `p`: a
number for the impulsive lid, a callable `(x, t)` for the smooth lid.
"""
function cavity_lid_velocity(p::CaseParameters)
    speed = p["lid_speed"]
    configuration = p["configuration"]
    configuration == "impulsive" && return speed
    configuration == "smooth" || throw(ArgumentError("configuration must be impulsive or smooth; received $configuration."))
    tau = p["tau"]
    tau > 0 || throw(ArgumentError("tau must be positive."))
    return (x, t) -> speed * 16 * x^2 * (1 - x)^2 * (1 - exp(-(t / tau)^2))
end

"""Closed cavity: no-slip walls, the lid on `y = 1`, zero diffusive flux of the nutrient on every wall."""
cavity_boundary(p::CaseParameters) = ClosedDomainBoundaryData(top_velocity=cavity_lid_velocity(p))

# ==============================================================================
# 6. Physical and constitutive models
# ==============================================================================

"""
No growth and no consumption; harmonic viscosity `1/Re`, `Lambda_mu/Re`;
nutrient diffusivity `1/Pe`; the linear internal-tensor stress with modulus
`1/Ca`.
"""
function cavity_models(p::CaseParameters, N::Integer)
    return FSIModels(
        viscosity=phase_viscosity_model(p, 1 / p["Re"], p["Lambda_mu"] / p["Re"]),
        diffusivity=ConstantDiffusivity(1 / p["Pe"]),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=phase_field_method(p, N),
    )
end

# ==============================================================================
# 7. Numerical method
# ==============================================================================

"""The phase-field method: UWCDI with the regularization `delta_normal`."""
phase_field_method(p::CaseParameters, N::Integer) = PirozzoliUWCDIPhaseField(N; delta_normal=p["delta_normal"])

"""StructurePreservingPredictorCorrector on the closed cavity (mean-zero pressure gauge)."""
cavity_scheme(p::CaseParameters, settings::ControllerSettings) =
    StructurePreservingPredictorCorrector(boundary=cavity_boundary(p), cfl_max=p["cfl_max"],
                                          max_rejections=settings.max_rejections; solver_scheme_keywords(p)...)

# ==============================================================================
# 8. Time integration
# ==============================================================================

"""
Step selection of the run study: `dt_max`, the Courant target and, with the
solid, the elastic-wave limit. The temporal study uses `cavity_fixed_steps`.
"""
function cavity_controller(p::CaseParameters)
    return ControllerSettings(dt_max=p["dt_max"], cfl_target=p["cfl_target"],
                              elastic_wave_factor=p["solid"] ? p["elastic_wave_factor"] : 0.0,
                              elastic_modulus=1 / p["Ca"])
end

"""
    build_lid_driven_cavity(p; N=p["N"], settings) -> (sim, initialization)

The cavity of `p` on a uniform `N x N` grid (sections 3-7). The initial state
at rest is compatible: the initialization changes nothing. `initialization`
reports the constraint residual and the quadrature error of the indicator.
"""
function build_lid_driven_cavity(p::CaseParameters; N::Integer=p["N"], settings::ControllerSettings=cavity_controller(p))
    grid, metrics = cavity_grid(N)
    context = build_imex_context(metrics, cavity_models(p, N); numerics=IMEXNumerics(scheme=cavity_scheme(p, settings)))
    work = allocate_imex_workspace(metrics)
    state = cavity_initial_state(p, grid)
    result = make_velocity_compatible!(state, context, work)
    initialization = (
        constraint_linf = result.constraint_linf,
        quadrature_error = p["solid"] ? phase_quadrature_check(disk_distance(p), grid; width=interface_width(p, N)) : 0.0,
    )
    return Simulation(p, grid, metrics, context, work, state, settings), initialization
end

# ==============================================================================
# 9. Diagnostics and output
# ==============================================================================
#
# The time-series row (`cavity_series_row`, `CAVITY_SERIES_COLUMNS`), the shape
# of the disk (`cavity_shape_metrics`) and the errors against the semi-discrete
# reference (`cavity_semidiscrete_errors`) are shared with the open cavity
# (common/Diagnostics.jl, common/SemidiscreteReference.jl).

"""Per-interval maxima of the step reports, written in the time series."""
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

"""Field snapshot at the current time: the state and the diagnostic pressure."""
function snapshot(directory, sim)
    s = sim.state
    t = sim.controller.t
    pressure = diagnostic_pressure(s, t, sim.context, sim.work)
    write_field_snapshot(directory, @sprintf("t%08.4f", t),
                         Dict("phi" => s.phi, "resource" => s.resource, "U" => s.U, "V" => s.V, "sigma_xx" => s.sigma_xx,
                              "sigma_yy" => s.sigma_yy, "sigma_xy" => s.sigma_xy, "pressure" => pressure);
                         metadata=Dict("time" => float_bits(t)))
end

ratio_of(e) = [k == 1 ? NaN : e[k - 1] / e[k] for k in eachindex(e)]

# ==============================================================================
# 10. Studies and command-line entry point
# ==============================================================================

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

"""
    main(args)

Command-line entry point: `--mode=<study>` and `--name=value` overrides of
any parameter of sections 1 and 2.
"""
function main(args)
    args = configure_blas_threads!(args)
    p = lid_driven_cavity_parameters()
    mode = option_value(args, "mode", "smoke")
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
        note_fixed_options(args, mode, ("N", "T", "output_times", "temporal_N", "temporal_T", "temporal_steps",
                                        "reference_substeps"); hint="Use --mode=run or --mode=temporal to choose it.")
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

end # module LidDrivenCavityBenchmark

# Run the selected study only when this file is executed as a script; including
# it (from the tests or the REPL) only defines the module.
if abspath(PROGRAM_FILE) == @__FILE__
    LidDrivenCavityBenchmark.main(ARGS)
end

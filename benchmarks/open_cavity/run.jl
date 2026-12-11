# ==============================================================================
# Open cavity: an elastic disk growing in a lid-driven cavity with an aperture
# ==============================================================================
#
# The unit cavity [0, 1]^2 has an aperture aperture_start <= x <= aperture_end
# in its bottom side (PartiallyOpenBoundaryData), through which the volume
# produced by growth leaves; a lid y = 1 moves with the ramped speed
# lid_speed L(x) R(t). A disk of radius 0.2 centred at (0.6, 0.5) consumes the
# nutrient and grows. Three configurations share everything but the growth:
#
#   --configuration=control   no growth (Da_g = 0)
#   --configuration=growing   Da_g = Da_g_growing
#   --configuration=faster    Da_g = Da_g_faster
#
# This is a verification configuration of the partially open scheme, not a
# calibrated physical model.
#
# Usage, from the repository root:
#
#   julia --project=benchmarks benchmarks/open_cavity/run.jl
#   julia --project=benchmarks benchmarks/open_cavity/run.jl --mode=run --configuration=faster --N=64 --T=2
#
# or, from benchmarks/:
#
#   julia --project=. open_cavity/run.jl --mode=run --N=128 --Re=100 --Ca=10
#
# Studies (--mode):
#
#   run       one configuration on N x N cells to T, with a time series every
#             series_interval and field snapshots at output_times
#   temporal  temporal_N x temporal_N cells to temporal_T with temporal_steps
#             equal steps, against the semi-discrete reference computed with
#             reference_substeps RK4 substeps (checked against half as many);
#             the joins of the transport (sign changes of face velocities, at
#             the aperture and elsewhere, and changes of limiter branch) are
#             counted along the run with the most steps. The ramp time must be
#             a step endpoint of every run (checked).
#   smoke     the temporal study of the configuration of the parameters on
#             8 x 8 cells to 0.25 with the ramp 0.125 (8, 16, 32 steps, 512
#             substeps), then the three configurations, with the ramp of the
#             parameters, on 16 x 16 cells to 0.5: it sets N, T, output_times,
#             temporal_N, temporal_T, temporal_steps and reference_substeps
#             itself
#
# Outputs: output_directory/<study>/<run>/ with manifest.toml, series.csv or
# errors.csv, and field snapshots.

isdefined(@__MODULE__, :BenchmarkUtilities) ||
    include(joinpath(@__DIR__, "..", "common", "BenchmarkUtilities.jl"))

module OpenCavityBenchmark

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

using ..BenchmarkUtilities
using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators: classified_boundary_velocity_flux
using EulerianFSI.GrowthModels: growth_source!
using EulerianFSI.LogStructureTensor: psi_from_sigma
using Printf

export open_cavity_parameters, open_cavity_growth_rate, open_cavity_lid_velocity, build_open_cavity,
       open_cavity_series_row, OPEN_CAVITY_SERIES_COLUMNS, transport_branch_signature, count_branch_changes

# ==============================================================================
# 1. Physical parameters
# ==============================================================================

physical_parameters() = Pair{String,Any}[
    "configuration" => "growing",    # control (Da_g = 0) | growing | faster
    # Fluid and solid
    "Re" => 100.0,                   # Reynolds number: fluid viscosity 1/Re
    "Ca" => 10.0,                    # Cauchy number: elastic modulus 1/Ca
    "Lambda_mu" => 1.0,              # solid-to-fluid viscosity ratio (harmonic mean)
    "radius" => 0.2,                 # disk of radius `radius` centred at (center_x, center_y)
    "center_x" => 0.6,
    "center_y" => 0.5,
    # Nutrient, growth and consumption
    "Pe" => 100.0,                   # Peclet number: diffusivity 1/Pe
    "Da_g_growing" => 0.05,          # growth G = Da_g phi c/(K_G + c) of the growing configuration
    "Da_g_faster" => 0.10,           # ... and of the faster configuration
    "K_G" => 1.0,
    "Da_c" => 0.2,                   # consumption Da_c phi c/(K_C + c)
    "K_C" => 1.0,
    # Lid: speed lid_speed L(x) R(t), R(t) = sin^2(pi t/(2 t_r)) for t < t_r, 1 afterwards
    "lid_speed" => 1.0,
    "lid_ramp_time" => 0.5,          # t_r
    # Aperture in the bottom side and its data
    "aperture_start" => 0.375,
    "aperture_end" => 0.625,
    "outlet_pressure" => 0.0,        # pressure datum on the aperture
    "phi_inflow" => 0.0,             # indicator where the flow enters through the aperture
    "resource_inflow" => 1.0,        # nutrient where the flow enters through the aperture
    "resource_lid" => 1.0,           # Dirichlet datum of the nutrient on the lid side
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
    "T" => 2.0,                      # final time
    "dt_max" => 0.01,                # largest step
    "cfl_target" => 0.2,             # transport Courant number of the step selection
    "elastic_wave_factor" => 0.2,    # step <= factor h/c_e (c_e the elastic wave speed)
    # Temporal study (equal steps)
    "temporal_N" => 16,
    "temporal_T" => 0.75,
    "temporal_steps" => [24.0, 48.0, 96.0, 192.0],
    "reference_substeps" => 1536,    # RK4 substeps of the semi-discrete reference
    # Output (relative to the repository root)
    "output_times" => [0.0, 0.5, 1.0, 1.5, 2.0],   # field snapshots
    "series_interval" => 0.05,       # time between rows of the time series
    "output_directory" => "outputs/benchmarks/growth/open_cavity",
]

raw"""
Parameters of the unit cavity `[0, 1]^2` with an elastic disk that consumes a
resource and grows, driven by a lid, with an aperture
`aperture_start <= x <= aperture_end` in the bottom side through which the
volume produced by growth leaves the cavity (sections 1 and 2). This is a
verification configuration of the partially open scheme, not a calibrated
physical model.

- Configurations (`configuration`): `control` without growth (`Da_g = 0`;
  the aperture carries no net flux), `growing` with `Da_g = Da_g_growing` and
  `faster` with `Da_g = Da_g_faster`. Everything else is shared.
- Fluid and solid: `Re`, `Ca`, `Lambda_mu` and the disk (radius, centre,
  diffuse width `width_cells * h`) of the lid-driven cavity.
- Growth `G = Da_g phi c/(K_G + c)` and consumption `Da_c phi c/(K_C + c)`
  (`SaturatingResourceGrowth`, `SaturatingResourceConsumption`), resource
  diffusivity `1/Pe`, initial resource `1`.
- Lid: tangential velocity `lid_speed L(x) R(t)` with
  `L(x) = 16 x^2 (1 - x)^2`, which vanishes with its derivative at the
  corners, and `R(t) = sin^2(pi t/(2 t_r))` for `t < t_r`, `1` afterwards,
  `t_r = lid_ramp_time`. `R` is continuously differentiable with a jump of
  `R''` at `t_r`: a join of the data, at which the temporal argument applies
  on each side when `t_r` is a step endpoint.
- Aperture: pressure datum `outlet_pressure`; where the flow enters, the
  indicator `phi_inflow`, the tensor `B = I` and the resource
  `resource_inflow`. The resource has the Dirichlet datum `resource_lid` on
  the lid side and zero diffusive flux on the other sides, the aperture
  included.
- Initial state: the cell means of the disk, `B = I`, `c = 1` and the
  compatible projection of the fluid at rest, `u^0 = argmin |u|_M` subject
  to `D u = G(phi^0, c^0)` (with growth, an outflow through the aperture).

Runs use the time-step controller of the lid-driven cavity, with `t_r`
among their targets, so that a step ends there. The temporal study uses `temporal_steps` equal steps over
`[0, temporal_T]`, and `t_r` must be a step endpoint of every run and of the
reference (the driver checks it).
"""
open_cavity_parameters() = CaseParameters("open_cavity", 1, vcat(physical_parameters(), numerical_parameters(),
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
Initial state before the projection: the cell means of the compact profile
of the disk, `B = I`, `c = 1` and the fluid at rest. `build_open_cavity`
replaces the velocity by its compatible projection.
"""
function open_cavity_initial_state(p::CaseParameters, grid)
    N = grid.Nx
    phi = phase_cell_averages(disk_distance(p), grid; width=interface_width(p, N))
    return FSIState(zeros(N + 1, N), zeros(N, N + 1), phi, ones(N, N), ones(N, N), ones(N, N), zeros(N, N))
end

# ==============================================================================
# 5. Boundary conditions
# ==============================================================================

"""The lid datum `(x, t) -> lid_speed L(x) R(t)` of `p`."""
function open_cavity_lid_velocity(p::CaseParameters)
    speed = p["lid_speed"]
    ramp = p["lid_ramp_time"]
    ramp > 0 || throw(ArgumentError("lid_ramp_time must be positive."))
    R(t) = t < ramp ? sin(pi * t / (2 * ramp))^2 : 1.0
    return (x, t) -> speed * 16 * x^2 * (1 - x)^2 * R(t)
end

"""
The scheme-owned boundary data of `p`: no-slip walls, the lid on `y = 1`
with the Dirichlet datum `resource_lid` of the nutrient, and the aperture in
the bottom side (pressure datum and inflow data); zero diffusive flux of the
nutrient elsewhere, the aperture included.
"""
function open_cavity_boundary(p::CaseParameters)
    aperture = BoundaryOpening((p["aperture_start"], p["aperture_end"]); pressure=p["outlet_pressure"],
                               phi_inflow=p["phi_inflow"], resource_inflow=p["resource_inflow"])
    return PartiallyOpenBoundaryData(bottom_opening=aperture, top_velocity=open_cavity_lid_velocity(p),
                                     resource_top=Dirichlet(p["resource_lid"]))
end

# ==============================================================================
# 6. Physical and constitutive models
# ==============================================================================

"""The growth Damkohler number of the configuration of `p`."""
function open_cavity_growth_rate(p::CaseParameters)
    configuration = p["configuration"]
    configuration == "control" && return 0.0
    configuration == "growing" && return p["Da_g_growing"]
    configuration == "faster" && return p["Da_g_faster"]
    throw(ArgumentError("configuration must be control, growing or faster; received $configuration."))
end

"""
Saturating growth (rate of the configuration) and consumption, harmonic
viscosity `1/Re`, `Lambda_mu/Re`, nutrient diffusivity `1/Pe` and the linear
internal-tensor stress with modulus `1/Ca`.
"""
function open_cavity_models(p::CaseParameters, N::Integer)
    return FSIModels(
        growth_source=SaturatingResourceGrowth(open_cavity_growth_rate(p), p["K_G"]),
        resource_consumption=SaturatingResourceConsumption(p["Da_c"], p["K_C"]),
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

"""StructurePreservingPredictorCorrector on the partially open cavity."""
open_cavity_scheme(p::CaseParameters, settings::ControllerSettings) =
    StructurePreservingPredictorCorrector(boundary=open_cavity_boundary(p), cfl_max=p["cfl_max"],
                                          max_rejections=settings.max_rejections; solver_scheme_keywords(p)...)

# ==============================================================================
# 8. Time integration
# ==============================================================================

"""
Step selection of the run study: `dt_max`, the Courant target and the
elastic-wave limit. The temporal study uses `cavity_fixed_steps`.
"""
function open_cavity_controller(p::CaseParameters)
    return ControllerSettings(dt_max=p["dt_max"], cfl_target=p["cfl_target"],
                              elastic_wave_factor=p["elastic_wave_factor"], elastic_modulus=1 / p["Ca"])
end

"""
    build_open_cavity(p; N=p["N"], settings) -> (sim, initialization)

The open cavity of `p` on a uniform `N x N` grid (sections 3-7), initialized
by the compatible projection of the fluid at rest. `initialization` reports
the constraint residual, the norm `|u^0|_M` of the projected velocity (the
size of the initial correction), the net outflow through the aperture and
the integrated growth, which agree by the discrete divergence theorem, and
the quadrature error of the indicator.
"""
function build_open_cavity(p::CaseParameters; N::Integer=p["N"], settings::ControllerSettings=open_cavity_controller(p))
    grid, metrics = cavity_grid(N)
    context = build_imex_context(metrics, open_cavity_models(p, N);
                                 numerics=IMEXNumerics(scheme=open_cavity_scheme(p, settings)))
    work = allocate_imex_workspace(metrics)
    state = open_cavity_initial_state(p, grid)
    result = make_velocity_compatible!(state, context, work)
    G = zeros(N, N)
    growth_source!(G, context.models.growth_source, state.phi, state.resource)
    initialization = (
        constraint_linf = result.constraint_linf,
        correction_norm = velocity_mass_norm(state.U, state.V, context),
        aperture_outflow = classified_boundary_velocity_flux(context.scheme_operators, state.U, state.V).bottom,
        growth_integral = cell_integral(G, metrics),
        quadrature_error = phase_quadrature_check(disk_distance(p), grid; width=interface_width(p, N)),
    )
    return Simulation(p, grid, metrics, context, work, state, settings), initialization
end

# ==============================================================================
# 9. Diagnostics and output
# ==============================================================================

"""Indices along the bottom side of the faces of the aperture."""
open_cavity_aperture_faces(sim::Simulation) = findall(==(:pressure), sim.context.scheme_operators.geometry.bottom)

raw"""
    transport_branch_signature(sim) -> NamedTuple

Branches of the transport operators at the current state of a partially open
cavity: the signs of the normal velocities of the aperture faces (inflow or
outflow, which select the donors there) and of all faces (the upwind donors
of the indicator, log-tensor and resource fluxes), and the active term of the
Koren limiter of each log-tensor component at each limited face (`0` at an
extremum, else the index of the active term of
`min(2|b|, |a + 2b|/3, 2|a|)`, as in `LogStructureTensor`). A change between
two states marks a join of the semi-discrete right-hand side, which is
Lipschitz but not differentiable there; finitely many joins keep the
fixed-grid order, but make the observed ratios depend on where each join
falls within its step.
"""
function transport_branch_signature(sim::Simulation)
    s = sim.state
    cache = predictor_corrector_cache(sim.work)
    p, q = cache.psi_valid ? (cache.psi_p, cache.psi_q) : _signature_log(s)
    return (
        aperture = sign.(s.V[open_cavity_aperture_faces(sim), 1]),
        faces = vcat(sign.(vec(s.U)), sign.(vec(s.V))),
        limiter = vcat(_koren_branches(p, s.U, s.V), _koren_branches(q, s.U, s.V)),
    )
end

function _signature_log(s::FSIState)
    p, q = similar(s.phi), similar(s.phi)
    for k in eachindex(p)
        p[k], q[k] = psi_from_sigma(s.sigma_xx[k], s.sigma_yy[k], s.sigma_xy[k])
    end
    return p, q
end

function _koren_branches(field, U, V)
    Nx, Ny = size(field)
    branch(a, b) = a * b <= 0 ? 0 : argmin((2abs(b), abs(a + 2b) / 3, 2abs(a)))
    out = Int[]
    for j in 1:Ny, i in 2:Nx
        c, s = U[i, j] >= 0 ? (i - 1, -1) : (i, 1)
        (2 <= c <= Nx - 1) && push!(out, branch(field[c, j] - field[c + s, j], field[c - s, j] - field[c, j]))
    end
    for j in 2:Ny, i in 1:Nx
        c, s = V[i, j] >= 0 ? (j - 1, -1) : (j, 1)
        (2 <= c <= Ny - 1) && push!(out, branch(field[i, c] - field[i, c + s], field[i, c - s] - field[i, c]))
    end
    return out
end

"""
Number of aperture faces, faces and limited faces whose branch differs
between two signatures (a limited face whose stencil moved with its upwind
direction counts as changed).
"""
function count_branch_changes(a, b)
    limiter = length(a.limiter) == length(b.limiter) ? count(a.limiter .!= b.limiter) :
              abs(length(a.limiter) - length(b.limiter))
    return (aperture = count(a.aperture .!= b.aperture), faces = count(a.faces .!= b.faces), limiter = limiter)
end

"""Columns of the time series written by `open_cavity_series_row`."""
const OPEN_CAVITY_SERIES_COLUMNS = vcat(
    filter(!=("max_gauge_multiplier"), CAVITY_SERIES_COLUMNS),
    ["aperture_outflow", "growth_integral", "aperture_inflow_faces", "resource_min", "max_theta"],
)

"""
One row of the open-cavity series at the current state: the columns of
`cavity_series_row` (without the gauge multiplier, which a partially open
domain does not have), the net outflow through the aperture, the integrated
growth, the number of aperture faces with inflow, the smallest resource, and
the largest corrector weight `theta` over the steps since the previous row.
"""
function open_cavity_series_row(sim::Simulation, interval::AbstractDict)
    row = cavity_series_row(sim, interval)
    delete!(row, "max_gauge_multiplier")
    s = sim.state
    G = zeros(size(s.phi))
    growth_source!(G, sim.context.models.growth_source, s.phi, s.resource)
    row["aperture_outflow"] = classified_boundary_velocity_flux(sim.context.scheme_operators, s.U, s.V).bottom
    row["growth_integral"] = cell_integral(G, sim.metrics)
    row["aperture_inflow_faces"] = count(>(0), s.V[open_cavity_aperture_faces(sim), 1])
    row["resource_min"] = minimum(s.resource)
    row["max_theta"] = get(interval, "max_theta", 0.0)
    return row
end

"""Per-interval maxima of the step reports, written in the time series."""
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

"""
    main(args)

Command-line entry point: `--mode=<study>` and `--name=value` overrides of
any parameter of sections 1 and 2.
"""
function main(args)
    args = configure_blas_threads!(args)
    p = open_cavity_parameters()
    mode = option_value(args, "mode", "smoke")
    mode in ("smoke", "run", "temporal") || throw(ArgumentError("Unknown mode $mode."))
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

end # module OpenCavityBenchmark

# Run the selected study only when this file is executed as a script; including
# it (from the tests or the REPL) only defines the module.
if abspath(PROGRAM_FILE) == @__FILE__
    OpenCavityBenchmark.main(ARGS)
end

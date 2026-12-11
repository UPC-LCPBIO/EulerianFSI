# ==============================================================================
# Kolmogorov flow: a growing body in Kolmogorov-type flow on the open x-periodic strip
# ==============================================================================
#
# The strip [0, 1]^2 is periodic in x, with a wall at y = 0 and the open
# boundary Gamma at y = 1, and is forced by f = (A sin(2 pi n y), 0),
# A = (2 pi n)^2/Re, whose laminar solution is u = (sin(2 pi n y), 0). A
# pure-fluid precursor (phi = 0) develops from the perturbed laminar flow and
# is checkpointed; each continuation restarts from that checkpoint, inserts a
# disk with B = I (except for the control without solid) and continues:
#
#   --control=none      no solid
#   --control=elastic   an elastic disk that consumes the nutrient (Da_g = 0)
#   --control=growing   a growing disk (Da_g)
#
# The precursor uses the complete scheme (--precursor_model=coupled), which
# also transports the passive log tensor of the fluid, or its fluid-only
# configuration (--precursor_model=fluid_only), which gives the same velocity
# and nutrient without it. Every continuation uses the complete scheme.
#
# Usage, from the repository root:
#
#   julia --project=benchmarks benchmarks/kolmogorov_flow/run.jl
#   julia --project=benchmarks benchmarks/kolmogorov_flow/run.jl --mode=precursor --N=64 --Re=1000 --precursor_T=20
#   julia --project=benchmarks benchmarks/kolmogorov_flow/run.jl --mode=continue --control=growing \
#         --checkpoint=outputs/benchmarks/growth/kolmogorov_strip/Re500_N32/checkpoint/precursor.toml
#
# Studies (--mode):
#
#   smoke      the precursor to precursor_T and its checkpoint, then the three
#              controls for continuation_T from it (sets --control itself)
#   precursor  the precursor and its checkpoint only
#   continue   one control (--control) from --checkpoint=path, a checkpoint of
#              a precursor with the same precursor parameters (N, Re, n, Pe,
#              Lambda_D, perturbation, delta_normal, cfl_max, cfl_target,
#              dt_max and, if fluid-only, precursor_model)
#   laminar    spatial convergence of the laminar flow (no perturbation, no
#              solid) on the grids laminar_grids to laminar_T (N only names
#              the output directory)
#
# Outputs: output_directory/Re<Re>_N<N>[_fluid_only]/ with the manifests, the
# time series, the checkpoint and field snapshots. The smoke defaults are far
# below the resolutions and windows of a development study, and no flow
# regime is inferred from them.

isdefined(@__MODULE__, :BenchmarkUtilities) ||
    include(joinpath(@__DIR__, "..", "common", "BenchmarkUtilities.jl"))

module KolmogorovFlowBenchmark

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

using ..BenchmarkUtilities
using EulerianFSI
using Printf
using TOML
using EulerianFSI.GrowthModels: growth_source!
using EulerianFSI.TransportConstitutive: AbstractBodyForce
import EulerianFSI.TransportConstitutive: body_force!

export kolmogorov_parameters, precursor_parameters, build_kolmogorov_precursor, kolmogorov_laminar_face_means,
       insert_solid!, build_kolmogorov_continuation, precursor_monitor, kolmogorov_series_row,
       KOLMOGOROV_SERIES_COLUMNS, TabulatedBodyForce

# ==============================================================================
# 1. Physical parameters
# ==============================================================================

physical_parameters() = Pair{String,Any}[
    # Fluid and forcing
    "Re" => 500.0,                   # Reynolds number: fluid viscosity 1/Re
    "n" => 2,                        # forcing wavenumber: f = (A sin(2 pi n y), 0), A = (2 pi n)^2/Re
    "perturbation" => 0.01,          # amplitude of the initial perturbation of the laminar flow
    # Nutrient
    "Pe" => 500.0,                   # Peclet number: diffusivity 1/Pe in the fluid
    "Lambda_D" => 0.2,               # solid-to-fluid diffusivity ratio (harmonic mean)
    # Solid of the continuation
    "control" => "growing",          # none | elastic | growing
    "Ca" => 1.0,                     # Cauchy number: elastic modulus 1/Ca
    "Lambda_mu" => 1.0,              # solid-to-fluid viscosity ratio (harmonic mean)
    "Da_g" => 0.05,                  # growth G = Da_g phi c/(K_G + c)
    "K_G" => 0.5,
    "Da_c" => 0.5,                   # consumption Da_c phi c/(K_C + c)
    "K_C" => 0.5,
    "radius" => 0.12,                # disk of radius `radius` centred at (center_x, center_y)
    "center_x" => 0.5,
    "center_y" => 0.5,
]

# ==============================================================================
# 2. Numerical parameters
# ==============================================================================

numerical_parameters() = Pair{String,Any}[
    "mode" => "smoke",               # study: smoke | precursor | continue | laminar
    # Mesh
    "N" => 32,                       # N x N cells
    "width_cells" => 4.0,            # full width of the diffuse interface of the disk, in cells
    # Phase field and scheme
    "delta_normal" => 0.01,          # UWCDI regularization of the interface normal
    "precursor_model" => "coupled",  # scheme of the precursor: coupled | fluid_only
    "cfl_max" => 1.0,                # admissible transport Courant number of the scheme
    # Time integration
    "precursor_T" => 2.0,            # duration of the precursor
    "continuation_T" => 0.5,         # duration of each continuation
    "dt_max" => 0.02,                # largest step
    "cfl_target" => 0.5,             # transport Courant number of the step selection
    "elastic_wave_factor" => 0.5,    # step <= factor h/c_e with the solid (c_e the elastic wave speed)
    # Laminar study
    "laminar_grids" => [16.0, 32.0, 64.0],
    "laminar_T" => 1.0,
    # Output (relative to the repository root)
    "series_interval" => 0.05,       # time between rows of the time series
    "snapshot_interval" => 0.25,     # time between field snapshots of a continuation
    "output_directory" => "outputs/benchmarks/growth/kolmogorov_strip",
]

raw"""
Parameters of the strip (sections 1 and 2). The precursor (`phi = 0`) uses
`Re`, `n`, `N`, `Pe`, the nutrient data, the time controller and
`precursor_model`; the continuation adds the solid and the control:

- `control = none`: continuation of the precursor without a solid;
- `control = elastic`: an elastic disk with `Da_g = 0` (it still consumes);
- `control = growing`: a growing disk with `Da_g`.

The precursor is computed by the complete scheme (`precursor_model =
coupled`), which also transports the passive logarithm of the fluid, or by its
fluid-only configuration (`precursor_model = fluid_only`), which gives the
same velocity and resource without computing that logarithm (see
`StructurePreservingPredictorCorrector`). Every continuation uses the complete
scheme.

The forcing is `KolmogorovBodyForce(A, 2 pi n)` with `A = (2 pi n)^2/Re`,
for which the laminar solution is `u = (sin(2 pi n y), 0)` with constant
pressure. The smoke defaults are far below the resolutions and windows of a
development study.
"""
kolmogorov_parameters() = CaseParameters("kolmogorov_strip", 1, vcat(physical_parameters(), numerical_parameters(),
                                                                    solver_option_parameters(equal_viscosity=true)))

# ==============================================================================
# 3. Computational domain and mesh
# ==============================================================================
#
# The unit strip [0, 1]^2, periodic in x, with a fixed wall at y = 0 and the
# open boundary Gamma at y = 1, on N x N uniform cells. The simulation itself
# is built on this grid by `build_channel_simulation` (common/Runner.jl).

"""The uniform `N x N` grid of the unit strip."""
channel_grid(N::Integer) = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)

# ==============================================================================
# 4. Initial conditions
# ==============================================================================

"""Exact face means of the laminar velocity `(sin(2 pi n y), 0)`."""
function kolmogorov_laminar_face_means(grid, n::Integer)
    k = 2pi * n
    U = [(cos(k * grid.y_v[j]) - cos(k * grid.y_v[j + 1])) / (k * (grid.y_v[j + 1] - grid.y_v[j]))
         for i in 1:(grid.Nx + 1), j in 1:grid.Ny]
    return U, zeros(grid.Nx, grid.Ny + 1)
end

"""
Initial state of the precursor: `phi = 0`, `B = I`,
`c = 1 + 0.2 cos(2 pi x) sin(pi y)^2` (cell means), and the laminar flow plus
the solenoidal perturbation `(d_y psi, -d_x psi)`,
`psi = perturbation/(2 pi) sin(2 pi x) sin(pi y)^2` (exact face fluxes of
`psi`, hence `D u = 0`, periodic and zero on the wall and `Gamma`).
"""
function precursor_initial_state(p::CaseParameters, grid; perturbation::Real=p["perturbation"])
    N = grid.Nx
    Ul, Vl = kolmogorov_laminar_face_means(grid, p["n"])
    psi(x, y) = perturbation / (2pi) * sin(2pi * x) * sin(pi * y)^2
    Up, Vp = streamfunction_face_velocities(psi, grid)
    c = cell_averages((x, y) -> 1 + 0.2 * cos(2pi * x) * sin(pi * y)^2, grid; n=8)
    return (phi=zeros(N, N), resource=c, U=Ul .+ Up, V=Vl .+ Vp)
end

"""
    insert_solid!(sim, p) -> NamedTuple

Insertion of a new solid at the current time: `phi` is the cell mean of the
compact profile of the disk (`radius`, centre, full width
`width_cells * h`, periodic in x), `B = I` throughout the domain (a new
elastic reference), the resource and the velocity guess are those of the
state. The workspace is reset, since the material fields are now external,
and the velocity is replaced by its compatible projection with the new
growth rate. The ledgers restart at the insertion time. Returns the size of
the projection (`M`-norm and maximum of the change, relative to the norm and
maximum of the velocity before insertion) and the resource and kinetic
energy before and after.
"""
function insert_solid!(sim::Simulation, p::CaseParameters)
    grid, metrics = sim.grid, sim.metrics
    h = 1 / grid.Nx
    sdf(x, y) = disk_signed_distance(x, y, (p["center_x"], p["center_y"]), p["radius"]; period_x=1.0)
    s = sim.state
    U0, V0 = copy(s.U), copy(s.V)
    resource_before = cell_integral(s.resource, metrics)
    energy_before = kinetic_energy(U0, V0, sim.context)
    s.phi .= phase_cell_averages(sdf, grid; width=p["width_cells"] * h)
    s.sigma_xx .= 1.0
    s.sigma_yy .= 1.0
    s.sigma_xy .= 0.0
    sim.work = allocate_imex_workspace(metrics)
    result = make_velocity_compatible!(s, sim.context, sim.work)
    dU, dV = s.U .- U0, s.V .- V0
    reset_ledger!(sim)
    return (
        time = sim.controller.t,
        constraint_linf = result.constraint_linf,
        correction_mass_norm = velocity_mass_norm(dU, dV, sim.context),
        correction_max = max(maximum(abs, dU), maximum(abs, dV)),
        velocity_mass_norm = velocity_mass_norm(U0, V0, sim.context),
        velocity_max = max(maximum(abs, U0), maximum(abs, V0)),
        resource_before = resource_before, resource_after = cell_integral(s.resource, metrics),
        kinetic_energy_before = energy_before, kinetic_energy_after = kinetic_energy(s.U, s.V, sim.context),
        phase_volume = cell_integral(s.phi, metrics),
    )
end

# ==============================================================================
# 5. Boundary conditions
# ==============================================================================

"""Boundary data of the strip: `p_Gamma = 0`, inflow `phi = 0`, `B = I`, `c = 1`, `c_D = 1` on `Gamma`."""
kolmogorov_boundary() = OpenChannelBoundaryData(outlet_pressure=0.0, phi_inflow=0.0, resource_inflow=1.0,
                                                resource_outlet=Dirichlet(1.0))

# ==============================================================================
# 6. Physical and constitutive models
# ==============================================================================

"""Forcing amplitude `A = (2 pi n)^2/Re` of the laminar solution `u = (sin(2 pi n y), 0)`."""
forcing_amplitude(p) = (2pi * p["n"])^2 / p["Re"]

"""
Saturating growth (rate `growth_rate`) and consumption, harmonic viscosity
`1/Re`, `Lambda_mu/Re` and diffusivity `1/Pe`, `Lambda_D/Pe`, the linear
internal-tensor stress with modulus `1/Ca`, and the Kolmogorov forcing. With
`phi = 0` the growth, consumption and elastic stress vanish.
"""
function kolmogorov_models(p::CaseParameters; growth_rate::Real, elastic::Bool=true)
    N = p["N"]
    return FSIModels(
        growth_source=SaturatingResourceGrowth(growth_rate, p["K_G"]),
        resource_consumption=SaturatingResourceConsumption(p["Da_c"], p["K_C"]),
        viscosity=phase_viscosity_model(p, 1 / p["Re"], p["Lambda_mu"] / p["Re"]),
        diffusivity=HarmonicPhaseDiffusivity(1 / p["Pe"], p["Lambda_D"] / p["Pe"]),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=phase_field_method(p, N),
        body_force=KolmogorovBodyForce(forcing_amplitude(p), 2pi * p["n"]),
    )
end

"""
    TabulatedBodyForce(Fx, Fy)

A body force given by its values at the MAC points (constant in time). Used
only to build an exactly steady discrete state in a test; the production
forcing of the strip is `KolmogorovBodyForce`.
"""
struct TabulatedBodyForce <: AbstractBodyForce
    Fx::Matrix{Float64}
    Fy::Matrix{Float64}
end

function body_force!(Fx, Fy, model::TabulatedBodyForce, t::Real, metrics::MeshMetrics)
    size(Fx) == size(model.Fx) && size(Fy) == size(model.Fy) || throw(DimensionMismatch("Force arrays do not match."))
    copyto!(Fx, model.Fx)
    copyto!(Fy, model.Fy)
    return Fx, Fy
end

# ==============================================================================
# 7. Numerical method
# ==============================================================================
#
# StructurePreservingPredictorCorrector with the admissible Courant number
# cfl_max (built by `build_channel_simulation`): its complete configuration,
# or its fluid-only configuration for the precursor; the UWCDI phase-field
# transport of the indicator.

"""The phase-field method: UWCDI with the regularization `delta_normal`."""
phase_field_method(p::CaseParameters, N::Integer) = PirozzoliUWCDIPhaseField(N; delta_normal=p["delta_normal"])

"""Whether the precursor uses the fluid-only configuration of the scheme (`precursor_model`)."""
function precursor_fluid_only(p::CaseParameters)
    model = haskey(p.values, "precursor_model") ? p["precursor_model"] : "coupled"
    model in ("coupled", "fluid_only") || throw(ArgumentError("precursor_model must be coupled or fluid_only."))
    return model == "fluid_only"
end

# ==============================================================================
# 8. Time integration
# ==============================================================================

"""
Step selection: `dt_max`, the Courant target and, with an elastic solid
(`elastic_modulus > 0`), the elastic-wave limit.
"""
function kolmogorov_controller(p::CaseParameters; elastic_modulus=0.0)
    return ControllerSettings(dt_max=p["dt_max"], cfl_target=p["cfl_target"],
                              elastic_wave_factor=elastic_modulus > 0 ? p["elastic_wave_factor"] : 0.0,
                              elastic_modulus=elastic_modulus)
end

"""The parameters that define the precursor; their hash identifies its checkpoints."""
const PRECURSOR_KEYS = ("Re", "n", "N", "Pe", "Lambda_D", "perturbation", "delta_normal", "cfl_max",
                        "cfl_target", "dt_max")

"""
The subset of `p` that defines the precursor; its hash identifies precursor
checkpoints. `precursor_model` is included only for the fluid-only precursor,
so that the parameters and hashes of the complete precursor are unchanged.
"""
function precursor_parameters(p::CaseParameters)
    entries = Pair{String,Any}[k => p[k] for k in PRECURSOR_KEYS]
    precursor_fluid_only(p) && push!(entries, "precursor_model" => p["precursor_model"])
    for name in SOLVER_OPTION_NAMES          # not hashed: carried to the precursor's scheme and models
        haskey(p.values, name) && push!(entries, name => p[name])
    end
    return CaseParameters("kolmogorov_strip_precursor", 1, entries)
end

"""
    build_kolmogorov_precursor(p; perturbation=p["perturbation"]) -> (sim, init)

The pure-fluid precursor (`phi = 0`, `B = I`) with the initial state of
section 4. With `phi = 0` the growth, consumption and elastic stress vanish.
The complete scheme (`precursor_model = coupled`) still transports `Psi`
passively; the fluid-only configuration (`precursor_model = fluid_only`) keeps
`Psi = 0` and gives the same velocity and resource.
"""
function build_kolmogorov_precursor(p::CaseParameters; perturbation::Real=p["perturbation"])
    N = p["N"]
    initial = precursor_initial_state(p, channel_grid(N); perturbation=perturbation)
    return build_channel_simulation(precursor_parameters(p); N=N, boundary=kolmogorov_boundary(),
        models=kolmogorov_models(p; growth_rate=p["Da_g"]), phi=initial.phi, resource=initial.resource,
        U=initial.U, V=initial.V, settings=kolmogorov_controller(p), cfl_max=p["cfl_max"],
        fluid_only=precursor_fluid_only(p))
end

"""
    build_kolmogorov_continuation(p, checkpoint) -> sim

A simulation of the continuation parameters (control and solid parameters
included) restored from a precursor checkpoint: the checkpoint must have been
written by a precursor of the same `precursor_parameters(p)` (hash checked,
`precursor_model` included), and its state, cache and controller are
restored exactly. The continuation uses the complete scheme whichever
precursor wrote the checkpoint. The ledgers of the
continuation start at the checkpoint time for every control (the precursor
ledgers remain in the checkpoint). For the `elastic` control the growth rate
is zero; the consumption is unchanged.
"""
function build_kolmogorov_continuation(p::CaseParameters, checkpoint::AbstractString)
    meta = TOML.parsefile(checkpoint)["metadata"]
    meta["parameter_hash"] == parameter_hash(precursor_parameters(p)) || throw(ArgumentError(
        "The checkpoint was not written by the precursor of these parameters."
    ))
    N = p["N"]
    growth_rate = p["control"] == "elastic" ? 0.0 : p["Da_g"]
    p["control"] in ("none", "elastic", "growing") || throw(ArgumentError("control must be none, elastic or growing."))
    sim, _ = build_channel_simulation(precursor_parameters(p); N=N, boundary=kolmogorov_boundary(),
        models=kolmogorov_models(p; growth_rate=growth_rate), phi=zeros(N, N), resource=ones(N, N),
        U=zeros(N + 1, N), V=zeros(N, N + 1), settings=kolmogorov_controller(p; elastic_modulus=1 / p["Ca"]),
        cfl_max=p["cfl_max"])
    load_checkpoint!(sim, checkpoint)
    reset_ledger!(sim)
    sim.parameters = p
    return sim
end

raw"""
Monitor of the passive logarithm during the precursor: returns `nothing` to
continue, or the reason to stop. A run stops when the stored tensor is no
longer symmetric positive definite in some cell or a field is not finite.
Nothing is truncated or damped; `r_max` and the stored-component diagnostics
are recorded in the time series.
"""
function precursor_monitor(sim::Simulation, report)
    report.non_spd_cells > 0 && return "stored tensor not positive definite in $(report.non_spd_cells) cells (r_max = $(report.maximum_log_tensor_norm))"
    for name in (:U, :V, :phi, :resource)
        all(isfinite, getfield(sim.state, name)) || return "non-finite $(name)"
    end
    return nothing
end

# ==============================================================================
# 9. Diagnostics and output
# ==============================================================================

"""Columns of the time series written by `kolmogorov_series_row`."""
const KOLMOGOROV_SERIES_COLUMNS = [
    "time", "steps", "rejections", "dt", "kinetic_energy", "enstrophy", "net_top_flow", "max_abs_top_velocity",
    "mode_1", "mode_2", "mode_3", "mode_4", "resource_mean", "resource_variance", "resource_phase_mean",
    "r_max", "exact_minimum_eigenvalue", "stored_minimum_eigenvalue", "stored_determinant_error", "non_spd_cells",
    "phase_volume", "growth_integral", "ledger_phase_production", "ledger_phase_outflow",
    "ledger_resource_consumption", "max_elastic_stress", "centroid_x", "centroid_y", "circularity",
    "effective_thickness", "minimum_top_distance", "transport_cfl", "provisional_transport_cfl",
]

"""One row of the time series at the current state."""
function kolmogorov_series_row(sim::Simulation, p::CaseParameters, report)
    s, metrics = sim.state, sim.metrics
    N = metrics.Nx
    cache = predictor_corrector_cache(sim.work)
    if cache.psi_valid
        st = structural_diagnostics(cache.psi_p, cache.psi_q, s)
    else
        st = (r_max = NaN, exact_minimum_eigenvalue = NaN, stored_minimum_eigenvalue = NaN,
              stored_maximum_abs_determinant_error = NaN, stored_non_spd_cells = 0)
    end
    modes = horizontal_mode_energies(s.U, s.V, metrics; kmax=4)
    stats = field_statistics(s.resource, s.phi, metrics)
    G = zeros(N, N)
    growth_source!(G, sim.context.models.growth_source, s.phi, s.resource)
    volume = cell_integral(s.phi, metrics)
    shape = volume > 0 ? shape_metrics(s.phi, sim.grid, metrics) : nothing
    stress = 0.0
    for k in eachindex(s.phi)
        stress = max(stress, s.phi[k] / p["Ca"] * max(abs(s.sigma_xx[k] - 1), abs(s.sigma_yy[k] - 1), abs(s.sigma_xy[k])))
    end
    top = s.V[:, N + 1]
    return (
        time = sim.controller.t, steps = sim.controller.steps, rejections = sim.controller.rejections,
        dt = sim.controller.last_dt,
        kinetic_energy = kinetic_energy(s.U, s.V, sim.context), enstrophy = enstrophy(s.U, s.V, metrics),
        net_top_flow = sum(top) / N, max_abs_top_velocity = maximum(abs, top),
        mode_1 = modes[1], mode_2 = modes[2], mode_3 = modes[3], mode_4 = modes[4],
        resource_mean = stats.mean, resource_variance = stats.variance, resource_phase_mean = stats.phase_weighted_mean,
        r_max = st.r_max, exact_minimum_eigenvalue = st.exact_minimum_eigenvalue,
        stored_minimum_eigenvalue = st.stored_minimum_eigenvalue,
        stored_determinant_error = st.stored_maximum_abs_determinant_error, non_spd_cells = st.stored_non_spd_cells,
        phase_volume = volume, growth_integral = cell_integral(G, metrics),
        ledger_phase_production = sim.ledger["phase_production"], ledger_phase_outflow = sim.ledger["phase_outflow"],
        ledger_resource_consumption = sim.ledger["resource_consumption"], max_elastic_stress = stress,
        centroid_x = shape === nothing ? NaN : shape.centroid[1], centroid_y = shape === nothing ? NaN : shape.centroid[2],
        circularity = shape === nothing ? NaN : shape.circularity,
        effective_thickness = shape === nothing ? NaN : shape.effective_thickness,
        minimum_top_distance = shape === nothing ? NaN : shape.minimum_top_distance,
        transport_cfl = report === nothing ? NaN : report.transport_cfl,
        provisional_transport_cfl = report === nothing ? NaN : report.provisional_transport_cfl,
    )
end

# ==============================================================================
# 10. Studies and command-line entry point
# ==============================================================================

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
                       "checkpoint" => relpath(checkpoint, repository_root()),
                       "continuation" => checkpoint_continuation(checkpoint, sim)))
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

"""
    main(args)

Command-line entry point: `--mode=<study>`, `--checkpoint=path` (continue)
and `--name=value` overrides of any parameter of sections 1 and 2. A
relative checkpoint path is read from the working directory or, failing
that, from the repository root.
"""
function main(args)
    args = configure_blas_threads!(args)
    p = kolmogorov_parameters()
    p["mode"] = option_value(args, "mode", "smoke")
    apply_overrides!(p, filter(a -> !startswith(a, "--checkpoint="), args))
    suffix = p["precursor_model"] == "fluid_only" ? "_fluid_only" : ""
    directory = joinpath(repository_root(), p["output_directory"], @sprintf("Re%g_N%d%s", p["Re"], p["N"], suffix))
    mkpath(directory)
    mode = p["mode"]
    if mode == "laminar"
        write_run_manifest(joinpath(directory, "laminar_manifest.toml"), p)
        run_laminar(p, directory)
    elseif mode in ("smoke", "precursor")
        mode == "smoke" && note_fixed_options(args, mode, ("control",); hint="It runs the three controls.")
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
        checkpoint = option_value(args, "checkpoint", "")
        isempty(checkpoint) && throw(ArgumentError("--checkpoint=path is required in continue mode."))
        run_control(p, input_path(checkpoint), directory)
    else
        throw(ArgumentError("Unknown mode $mode."))
    end
end

end # module KolmogorovFlowBenchmark

# Run the selected study only when this file is executed as a script; including
# it (from the tests or the REPL) only defines the module.
if abspath(PROGRAM_FILE) == @__FILE__
    KolmogorovFlowBenchmark.main(ARGS)
end

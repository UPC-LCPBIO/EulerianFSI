# Growing body in Kolmogorov-type flow on the open x-periodic strip.

export kolmogorov_parameters, precursor_parameters, build_kolmogorov_precursor, kolmogorov_laminar_face_means,
       insert_solid!, build_kolmogorov_continuation, precursor_monitor, kolmogorov_series_row,
       KOLMOGOROV_SERIES_COLUMNS, TabulatedBodyForce

raw"""
Parameters of the strip. The precursor (`phi = 0`) uses `Re`, `n`, `N`,
`Pe`, the nutrient data, the time controller and `precursor_model`; the
continuation adds the solid and the control:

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
function kolmogorov_parameters()
    return CaseParameters("kolmogorov_strip", 1, [
        "mode" => "smoke",
        "Re" => 500.0, "n" => 2, "N" => 32,
        "Pe" => 500.0, "Ca" => 1.0, "Lambda_mu" => 1.0, "Lambda_D" => 0.2,
        "Da_g" => 0.05, "Da_c" => 0.5, "K_G" => 0.5, "K_C" => 0.5,
        "radius" => 0.12, "center_x" => 0.5, "center_y" => 0.5, "width_cells" => 4.0,
        "perturbation" => 0.01,
        "precursor_T" => 2.0, "continuation_T" => 0.5,
        "control" => "growing",
        "precursor_model" => "coupled",
        "delta_normal" => 0.01,
        "cfl_max" => 1.0, "cfl_target" => 0.5, "dt_max" => 0.02,
        "elastic_wave_factor" => 0.5,
        "series_interval" => 0.05, "snapshot_interval" => 0.25,
        "laminar_grids" => [16.0, 32.0, 64.0], "laminar_T" => 1.0,
        "output_directory" => "outputs/benchmarks/growth/kolmogorov_strip",
    ])
end

const _PRECURSOR_KEYS = ("Re", "n", "N", "Pe", "Lambda_D", "perturbation", "delta_normal", "cfl_max",
                         "cfl_target", "dt_max")

"""
The subset of `p` that defines the precursor; its hash identifies precursor
checkpoints. `precursor_model` is included only for the fluid-only precursor,
so that the parameters and hashes of the complete precursor are unchanged.
"""
function precursor_parameters(p::CaseParameters)
    entries = Pair{String,Any}[k => p[k] for k in _PRECURSOR_KEYS]
    _precursor_fluid_only(p) && push!(entries, "precursor_model" => p["precursor_model"])
    return CaseParameters("kolmogorov_strip_precursor", 1, entries)
end

function _precursor_fluid_only(p::CaseParameters)
    model = haskey(p.values, "precursor_model") ? p["precursor_model"] : "coupled"
    model in ("coupled", "fluid_only") || throw(ArgumentError("precursor_model must be coupled or fluid_only."))
    return model == "fluid_only"
end

_amplitude(p) = (2pi * p["n"])^2 / p["Re"]

function _kolmogorov_models(p::CaseParameters; growth_rate::Real, elastic::Bool=true)
    N = p["N"]
    return FSIModels(
        growth_source=SaturatingResourceGrowth(growth_rate, p["K_G"]),
        resource_consumption=SaturatingResourceConsumption(p["Da_c"], p["K_C"]),
        viscosity=HarmonicPhaseViscosity(1 / p["Re"], p["Lambda_mu"] / p["Re"]),
        diffusivity=HarmonicPhaseDiffusivity(1 / p["Pe"], p["Lambda_D"] / p["Pe"]),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=PirozzoliUWCDIPhaseField(N; delta_normal=p["delta_normal"]),
        body_force=KolmogorovBodyForce(_amplitude(p), 2pi * p["n"]),
    )
end

"""Boundary data of the strip: `p_Gamma = 0`, inflow `phi = 0`, `B = I`, `c = 1`, `c_D = 1` on `Gamma`."""
_kolmogorov_boundary() = OpenChannelBoundaryData(outlet_pressure=0.0, phi_inflow=0.0, resource_inflow=1.0,
                                                 resource_outlet=Dirichlet(1.0))

"""Exact face means of the laminar velocity `(sin(2 pi n y), 0)`."""
function kolmogorov_laminar_face_means(grid, n::Integer)
    k = 2pi * n
    U = [(cos(k * grid.y_v[j]) - cos(k * grid.y_v[j + 1])) / (k * (grid.y_v[j + 1] - grid.y_v[j]))
         for i in 1:(grid.Nx + 1), j in 1:grid.Ny]
    return U, zeros(grid.Nx, grid.Ny + 1)
end

function _controller(p::CaseParameters; elastic_modulus=0.0)
    return ControllerSettings(dt_max=p["dt_max"], cfl_target=p["cfl_target"],
                              elastic_wave_factor=elastic_modulus > 0 ? p["elastic_wave_factor"] : 0.0,
                              elastic_modulus=elastic_modulus)
end

"""
    build_kolmogorov_precursor(p; perturbation=p["perturbation"], laminar_only=false) -> (sim, init)

The pure-fluid precursor (`phi = 0`, `B = I`), with
`c = 1 + 0.2 cos(2 pi x) sin(pi y)^2` (cell means) and the laminar flow plus
the solenoidal perturbation `(d_y psi, -d_x psi)`,
`psi = perturbation/(2 pi) sin(2 pi x) sin(pi y)^2` (exact face fluxes of
`psi`, hence `D u = 0`, periodic and zero on the wall and `Gamma`). With
`phi = 0` the growth, consumption and elastic stress vanish. The complete
scheme (`precursor_model = coupled`) still transports `Psi` passively; the
fluid-only configuration (`precursor_model = fluid_only`) keeps `Psi = 0` and
gives the same velocity and resource.
"""
function build_kolmogorov_precursor(p::CaseParameters; perturbation::Real=p["perturbation"])
    N = p["N"]
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    Ul, Vl = kolmogorov_laminar_face_means(grid, p["n"])
    psi(x, y) = perturbation / (2pi) * sin(2pi * x) * sin(pi * y)^2
    Up, Vp = streamfunction_face_velocities(psi, grid)
    c = cell_averages((x, y) -> 1 + 0.2 * cos(2pi * x) * sin(pi * y)^2, grid; n=8)
    return build_channel_simulation(precursor_parameters(p); N=N, boundary=_kolmogorov_boundary(),
        models=_kolmogorov_models(p; growth_rate=p["Da_g"]), phi=zeros(N, N), resource=c,
        U=Ul .+ Up, V=Vl .+ Vp, settings=_controller(p), cfl_max=p["cfl_max"],
        fluid_only=_precursor_fluid_only(p))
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
    sim, _ = build_channel_simulation(precursor_parameters(p); N=N, boundary=_kolmogorov_boundary(),
        models=_kolmogorov_models(p; growth_rate=growth_rate), phi=zeros(N, N), resource=ones(N, N),
        U=zeros(N + 1, N), V=zeros(N, N + 1), settings=_controller(p; elastic_modulus=1 / p["Ca"]),
        cfl_max=p["cfl_max"])
    load_checkpoint!(sim, checkpoint)
    reset_ledger!(sim)
    sim.parameters = p
    return sim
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

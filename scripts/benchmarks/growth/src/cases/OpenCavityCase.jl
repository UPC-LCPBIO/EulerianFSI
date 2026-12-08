# Elastic disk growing in a lid-driven cavity with an aperture in its bottom
# side: a partially open configuration of StructurePreservingPredictorCorrector
# (PartiallyOpenBoundaryData), with resource-driven growth.

export open_cavity_parameters, open_cavity_growth_rate, open_cavity_lid_velocity, build_open_cavity,
       open_cavity_series_row, OPEN_CAVITY_SERIES_COLUMNS, transport_branch_signature, count_branch_changes

raw"""
Parameters of the unit cavity `[0, 1]^2` with an elastic disk that consumes a
resource and grows, driven by a lid, with an aperture
`aperture_start <= x <= aperture_end` in the bottom side through which the
volume produced by growth leaves the cavity. This is a verification
configuration of the partially open scheme, not a calibrated physical model.

- Configurations (`configuration`): `control` without growth (`Da_g = 0`;
  the aperture carries no net flux), `growing` with `Da_g = Da_g_growing` and
  `faster` with `Da_g = Da_g_faster`. Everything else is shared.
- Fluid and solid: `Re`, `Ca`, `Lambda_mu` and the disk (radius, centre,
  diffuse width `width_cells * h`) of `lid_driven_cavity_parameters`.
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
function open_cavity_parameters()
    return CaseParameters("open_cavity", 1, [
        "configuration" => "growing",
        "N" => 32,
        "Re" => 100.0, "Ca" => 10.0, "Lambda_mu" => 1.0, "Pe" => 100.0,
        "Da_g_growing" => 0.05, "Da_g_faster" => 0.10, "K_G" => 1.0, "Da_c" => 0.2, "K_C" => 1.0,
        "lid_speed" => 1.0, "lid_ramp_time" => 0.5,
        "aperture_start" => 0.375, "aperture_end" => 0.625, "outlet_pressure" => 0.0,
        "phi_inflow" => 0.0, "resource_inflow" => 1.0, "resource_lid" => 1.0,
        "radius" => 0.2, "center_x" => 0.6, "center_y" => 0.5, "width_cells" => 4.0,
        "delta_normal" => 0.01,
        "cfl_max" => 1.0, "cfl_target" => 0.2, "dt_max" => 0.01, "elastic_wave_factor" => 0.2,
        "T" => 2.0,
        "output_times" => [0.0, 0.5, 1.0, 1.5, 2.0],
        "series_interval" => 0.05,
        "temporal_N" => 16, "temporal_T" => 0.75, "temporal_steps" => [24.0, 48.0, 96.0, 192.0],
        "reference_substeps" => 1536,
        "output_directory" => "outputs/benchmarks/growth/open_cavity",
    ])
end

"""The growth Damkohler number of the configuration of `p`."""
function open_cavity_growth_rate(p::CaseParameters)
    configuration = p["configuration"]
    configuration == "control" && return 0.0
    configuration == "growing" && return p["Da_g_growing"]
    configuration == "faster" && return p["Da_g_faster"]
    throw(ArgumentError("configuration must be control, growing or faster; received $configuration."))
end

"""The lid datum `(x, t) -> lid_speed L(x) R(t)` of `p`."""
function open_cavity_lid_velocity(p::CaseParameters)
    speed = p["lid_speed"]
    ramp = p["lid_ramp_time"]
    ramp > 0 || throw(ArgumentError("lid_ramp_time must be positive."))
    R(t) = t < ramp ? sin(pi * t / (2 * ramp))^2 : 1.0
    return (x, t) -> speed * 16 * x^2 * (1 - x)^2 * R(t)
end

function _open_cavity_models(p::CaseParameters, N::Integer)
    return FSIModels(
        growth_source=SaturatingResourceGrowth(open_cavity_growth_rate(p), p["K_G"]),
        resource_consumption=SaturatingResourceConsumption(p["Da_c"], p["K_C"]),
        viscosity=HarmonicPhaseViscosity(1 / p["Re"], p["Lambda_mu"] / p["Re"]),
        diffusivity=ConstantDiffusivity(1 / p["Pe"]),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=PirozzoliUWCDIPhaseField(N; delta_normal=p["delta_normal"]),
    )
end

function _open_cavity_controller(p::CaseParameters)
    return ControllerSettings(dt_max=p["dt_max"], cfl_target=p["cfl_target"],
                              elastic_wave_factor=p["elastic_wave_factor"], elastic_modulus=1 / p["Ca"])
end

"""The scheme-owned boundary data of `p`."""
function open_cavity_boundary(p::CaseParameters)
    aperture = BoundaryOpening((p["aperture_start"], p["aperture_end"]); pressure=p["outlet_pressure"],
                               phi_inflow=p["phi_inflow"], resource_inflow=p["resource_inflow"])
    return PartiallyOpenBoundaryData(bottom_opening=aperture, top_velocity=open_cavity_lid_velocity(p),
                                     resource_top=Dirichlet(p["resource_lid"]))
end

"""
    build_open_cavity(p; N=p["N"], settings) -> (sim, initialization)

The open cavity of `p` on a uniform `N x N` grid, initialized by the
compatible projection of the fluid at rest. `initialization` reports the
constraint residual, the norm `|u^0|_M` of the projected velocity (the size
of the initial correction), the net outflow through the aperture and the
integrated growth, which agree by the discrete divergence theorem, and the
quadrature error of the indicator.
"""
function build_open_cavity(p::CaseParameters; N::Integer=p["N"], settings::ControllerSettings=_open_cavity_controller(p))
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=false, periodic_y=false)
    scheme = StructurePreservingPredictorCorrector(boundary=open_cavity_boundary(p), cfl_max=p["cfl_max"],
                                                   max_rejections=settings.max_rejections)
    context = build_imex_context(metrics, _open_cavity_models(p, N); numerics=IMEXNumerics(scheme=scheme))
    work = allocate_imex_workspace(metrics)
    width = p["width_cells"] / N
    distance(x, y) = disk_signed_distance(x, y, (p["center_x"], p["center_y"]), p["radius"])
    phi = phase_cell_averages(distance, grid; width=width)
    state = FSIState(zeros(N + 1, N), zeros(N, N + 1), phi, ones(N, N), ones(N, N), ones(N, N), zeros(N, N))
    result = make_velocity_compatible!(state, context, work)
    G = zeros(N, N)
    growth_source!(G, context.models.growth_source, state.phi, state.resource)
    initialization = (
        constraint_linf = result.constraint_linf,
        correction_norm = velocity_mass_norm(state.U, state.V, context),
        aperture_outflow = classified_boundary_velocity_flux(context.scheme_operators, state.U, state.V).bottom,
        growth_integral = cell_integral(G, metrics),
        quadrature_error = phase_quadrature_check(distance, grid; width=width),
    )
    return Simulation(p, grid, metrics, context, work, state, settings), initialization
end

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

# Elastic disk in a lid-driven cavity: the closed configuration of
# StructurePreservingPredictorCorrector (ClosedDomainBoundaryData), without
# growth.

export lid_driven_cavity_parameters, cavity_lid_velocity, build_lid_driven_cavity, cavity_fixed_steps,
       cavity_shape_metrics, cavity_semidiscrete_errors, cavity_series_row, CAVITY_SERIES_COLUMNS

raw"""
Parameters of the cavity `[0, 1]^2` with an elastic disk and no growth.
Two lid configurations are kept apart:

- `configuration = impulsive`: the setting of the lid-driven cavity test of
  Sugiyama et al. (2011), with the values of the repository's four-stage
  driver `run_sugiyama_lid_driven_cavity.jl`: `Re = 100`, elastic modulus
  `1/Ca = 0.1`, solid viscosity equal to the fluid viscosity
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
function lid_driven_cavity_parameters()
    return CaseParameters("lid_driven_cavity", 1, [
        "configuration" => "impulsive",
        "solid" => true,
        "N" => 32,
        "Re" => 100.0, "Ca" => 10.0, "Lambda_mu" => 1.0, "Pe" => 100.0,
        "lid_speed" => 1.0, "tau" => 0.25,
        "radius" => 0.2, "center_x" => 0.6, "center_y" => 0.5, "width_cells" => 4.0,
        "delta_normal" => 0.01,
        "cfl_max" => 1.0, "cfl_target" => 0.2, "dt_max" => 0.01, "elastic_wave_factor" => 0.2,
        "T" => 8.2,
        "output_times" => [0.0, 1.17, 2.34, 3.52, 4.69, 5.86, 7.03, 8.20],
        "series_interval" => 0.05,
        "temporal_N" => 16, "temporal_T" => 0.5, "temporal_steps" => [32.0, 64.0, 128.0, 256.0],
        "reference_substeps" => 2048,
        "output_directory" => "outputs/benchmarks/growth/lid_driven_cavity",
    ])
end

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

function _cavity_models(p::CaseParameters, N::Integer)
    return FSIModels(
        viscosity=HarmonicPhaseViscosity(1 / p["Re"], p["Lambda_mu"] / p["Re"]),
        diffusivity=ConstantDiffusivity(1 / p["Pe"]),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=PirozzoliUWCDIPhaseField(N; delta_normal=p["delta_normal"]),
    )
end

function _cavity_controller(p::CaseParameters)
    return ControllerSettings(dt_max=p["dt_max"], cfl_target=p["cfl_target"],
                              elastic_wave_factor=p["solid"] ? p["elastic_wave_factor"] : 0.0,
                              elastic_modulus=1 / p["Ca"])
end

"""Controller of a run with `steps` equal steps over `[0, T]` and no retry."""
cavity_fixed_steps(T::Real, steps::Integer) = ControllerSettings(dt_max=T / steps, cfl_target=Inf, max_rejections=0)

"""
    build_lid_driven_cavity(p; N=p["N"], settings) -> (sim, initialization)

The cavity of `p` on a uniform `N x N` grid. The indicator is the cell mean
of the compact profile of the disk (zero for `solid = false`), `B = I`, the
resource is one and the velocity is zero, which is compatible: the
initialization changes nothing. `initialization` reports the constraint
residual and the quadrature error of the indicator.
"""
function build_lid_driven_cavity(p::CaseParameters; N::Integer=p["N"], settings::ControllerSettings=_cavity_controller(p))
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=false, periodic_y=false)
    boundary = ClosedDomainBoundaryData(top_velocity=cavity_lid_velocity(p))
    scheme = StructurePreservingPredictorCorrector(boundary=boundary, cfl_max=p["cfl_max"],
                                                   max_rejections=settings.max_rejections)
    context = build_imex_context(metrics, _cavity_models(p, N); numerics=IMEXNumerics(scheme=scheme))
    work = allocate_imex_workspace(metrics)
    width = p["width_cells"] / N
    distance(x, y) = disk_signed_distance(x, y, (p["center_x"], p["center_y"]), p["radius"])
    phi = p["solid"] ? phase_cell_averages(distance, grid; width=width) : zeros(N, N)
    state = FSIState(zeros(N + 1, N), zeros(N, N + 1), phi, ones(N, N), ones(N, N), ones(N, N), zeros(N, N))
    result = make_velocity_compatible!(state, context, work)
    initialization = (
        constraint_linf = result.constraint_linf,
        quadrature_error = p["solid"] ? phase_quadrature_check(distance, grid; width=width) : 0.0,
    )
    return Simulation(p, grid, metrics, context, work, state, settings), initialization
end

"""
    cavity_shape_metrics(phi, grid, metrics; level=0.5) -> NamedTuple

Shape of the body described by `phi` in the cavity (no periodic direction):
`volume = <phi>`, the centroid, the eigenvalues and orientation (radians, of
the major axis) of the second moments about the centroid, the perimeter as
the total variation `int |grad phi|` (centred cell gradients, one-sided next
to the walls), the circularity `4 pi volume / perimeter^2`, and the smallest
distance of a cell centre with `phi >= level` from the walls. Without
material (`<phi> = 0`, the pure-fluid control) every shape quantity is `NaN`.
"""
function cavity_shape_metrics(phi, grid, metrics; level::Real=0.5)
    Nx, Ny = metrics.Nx, metrics.Ny
    w = [metrics.dx_c[i] * metrics.dy_c[j] for i in 1:Nx, j in 1:Ny]
    volume = sum(w .* phi)
    volume > 0 || return (volume = volume, centroid = (NaN, NaN), moment_eigenvalues = (NaN, NaN), orientation = NaN,
                          perimeter = NaN, circularity = NaN, minimum_wall_distance = NaN)
    xc = sum(w[i, j] * phi[i, j] * grid.x_p[i] for i in 1:Nx, j in 1:Ny) / volume
    yc = sum(w[i, j] * phi[i, j] * grid.y_p[j] for i in 1:Nx, j in 1:Ny) / volume
    Ixx = Iyy = Ixy = 0.0
    for j in 1:Ny, i in 1:Nx
        m = w[i, j] * phi[i, j]
        dx, dy = grid.x_p[i] - xc, grid.y_p[j] - yc
        Ixx += m * dx^2
        Iyy += m * dy^2
        Ixy += m * dx * dy
    end
    E = eigen(Symmetric([Ixx Ixy; Ixy Iyy] ./ volume))
    major = E.vectors[:, 2]
    derivative(f, k, n, spacing) = k == 1 ? (f(2) - f(1)) / spacing[2] :
                                   k == n ? (f(n) - f(n - 1)) / spacing[n] :
                                   (f(k + 1) - f(k - 1)) / (spacing[k] + spacing[k + 1])
    perimeter = 0.0
    for j in 1:Ny, i in 1:Nx
        gx = derivative(k -> phi[k, j], i, Nx, metrics.dx_f)
        gy = derivative(k -> phi[i, k], j, Ny, metrics.dy_f)
        perimeter += w[i, j] * hypot(gx, gy)
    end
    inside = [(i, j) for i in 1:Nx, j in 1:Ny if phi[i, j] >= level]
    wall_distance = isempty(inside) ? NaN :
        minimum(min(grid.x_p[i], metrics.Lx - grid.x_p[i], grid.y_p[j], metrics.Ly - grid.y_p[j]) for (i, j) in inside)
    return (
        volume = volume,
        centroid = (xc, yc),
        moment_eigenvalues = (E.values[1], E.values[2]),
        orientation = atan(major[2], major[1]),
        perimeter = perimeter,
        circularity = perimeter > 0 ? 4pi * volume / perimeter^2 : NaN,
        minimum_wall_distance = wall_distance,
    )
end

"""
Maximum-norm differences between a cavity run and a semi-discrete reference
on the same grid (those of `semidiscrete_errors`: indicator, logarithm,
resource, velocity, diagnostic pressure in the mean-zero gauge), with the
stress `sigma = exp(Psi)` and the weighted mean of the diagnostic pressure.
"""
function cavity_semidiscrete_errors(sim::Simulation, z::SemidiscreteState)
    errors = semidiscrete_errors(sim, z)
    reference = semidiscrete_fsi_state(z)
    s = sim.state
    sigma = max(maximum(abs, s.sigma_xx .- reference.sigma_xx), maximum(abs, s.sigma_yy .- reference.sigma_yy),
                maximum(abs, s.sigma_xy .- reference.sigma_xy))
    pressure = diagnostic_pressure(s, sim.controller.t, sim.context, sim.work)
    return merge(errors, (sigma = sigma, pressure_mean = cell_integral(pressure, sim.metrics)))
end

"""Columns of the time series written by `cavity_series_row`."""
const CAVITY_SERIES_COLUMNS = [
    "time", "steps", "rejections", "last_dt", "kinetic_energy", "volume", "centroid_x", "centroid_y",
    "moment_minor", "moment_major", "orientation", "perimeter", "circularity", "minimum_wall_distance",
    "phi_min", "phi_max", "r_max", "stored_minimum_eigenvalue", "stored_maximum_abs_determinant_error",
    "non_spd_cells", "pressure_max", "pressure_weighted_mean", "max_constraint", "max_gauge_multiplier",
    "max_phase_defect", "max_complement_defect", "max_mixture_defect", "max_resource_defect",
    "max_mixture_outflow", "max_phase_outflow", "phase_integral", "resource_integral",
]

"""
One row of the cavity series at the current state. `interval` holds the
largest constraint residual, gauge multiplier, balance defects and boundary
outflows over the steps since the previous row (as accumulated by the driver).
"""
function cavity_series_row(sim::Simulation, interval::AbstractDict)
    s = sim.state
    t = sim.controller.t
    shape = cavity_shape_metrics(s.phi, sim.grid, sim.metrics)
    cache = predictor_corrector_cache(sim.work)
    p, q = cache.psi_valid ? (cache.psi_p, cache.psi_q) : (zeros(size(s.phi)), zeros(size(s.phi)))
    structure = structural_diagnostics(p, q, s)
    pressure = diagnostic_pressure(s, t, sim.context, sim.work)
    row = Dict{String,Any}(
        "time" => t, "steps" => sim.controller.steps, "rejections" => sim.controller.rejections,
        "last_dt" => sim.controller.last_dt, "kinetic_energy" => kinetic_energy(s.U, s.V, sim.context),
        "volume" => shape.volume, "centroid_x" => shape.centroid[1], "centroid_y" => shape.centroid[2],
        "moment_minor" => shape.moment_eigenvalues[1], "moment_major" => shape.moment_eigenvalues[2],
        "orientation" => shape.orientation, "perimeter" => shape.perimeter, "circularity" => shape.circularity,
        "minimum_wall_distance" => shape.minimum_wall_distance,
        "phi_min" => minimum(s.phi), "phi_max" => maximum(s.phi),
        "r_max" => structure.r_max, "stored_minimum_eigenvalue" => structure.stored_minimum_eigenvalue,
        "stored_maximum_abs_determinant_error" => structure.stored_maximum_abs_determinant_error,
        "non_spd_cells" => structure.stored_non_spd_cells,
        "pressure_max" => maximum(abs, pressure), "pressure_weighted_mean" => cell_integral(pressure, sim.metrics),
        "phase_integral" => cell_integral(s.phi, sim.metrics), "resource_integral" => cell_integral(s.resource, sim.metrics),
    )
    for key in ("max_constraint", "max_gauge_multiplier", "max_phase_defect", "max_complement_defect",
                "max_mixture_defect", "max_resource_defect", "max_mixture_outflow", "max_phase_outflow")
        row[key] = get(interval, key, 0.0)
    end
    return row
end

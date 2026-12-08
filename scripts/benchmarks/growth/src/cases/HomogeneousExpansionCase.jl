# Homogeneous expansion of a material filling the channel, and the reduced
# nutrient-diffusion control.

export homogeneous_expansion_parameters, homogeneous_expansion_variant!, build_homogeneous_expansion,
       homogeneous_expansion_errors, semidiscrete_errors, run_fixed_steps!,
       build_diffusion_control, diffusion_control_errors

"""
Parameters of the homogeneous expansion. `steps` fixes the number of equal
steps over `[0, T]` (no Courant target, no retries); `grids` and
`step_counts` list the runs of a variant.
"""
function homogeneous_expansion_parameters()
    return CaseParameters("homogeneous_expansion", 1, [
        "variant" => "smoke",
        "Re" => 5.0, "Ca" => 10 / 7, "Pe" => 10.0,
        "Da_g" => 0.6, "Da_c" => 0.2, "K_G" => 1.0, "K_C" => 1.0, "c0" => 1.0,
        "T" => 1.0,
        "grids" => [8.0, 16.0],
        "step_counts" => [64.0],
        "Pe_values" => [1.0, 0.01],
        "diffusion_T" => 0.1,
        "delta_normal" => 0.01,
        "cfl_max" => 1.0,
        "reference_substeps" => 4096,
        "reference_tolerance" => 1e-20,
        "output_directory" => "outputs/benchmarks/growth/homogeneous_expansion",
    ])
end

"""
Defaults of each variant (applied before the command-line overrides):

- `smoke`: `N = 8, 16`, 64 steps; errors against the exact solution;
- `space`: `N = 16, 32, 64`, 1024 steps (dt lambda <= 2, theta = 1/2, at
  every grid); errors against the exact solution;
- `time`: `N = 16`, 64 to 512 steps (theta = 1/2 throughout); errors against
  the semi-discrete reference on the same grid;
- `stiff`: `Pe = 1e-3` (dt lambda far above 2, so theta > 1/2), `N = 16`,
  32 to 256 steps; errors against the exact solution, no order expected;
- `diffusion`: the reduced diffusion control (`phi = 1`, no growth or
  consumption, `u = 0`), `Pe = 1, 0.01`, `N = 16, 32`, 16 to 64 steps over
  the same `T = diffusion_T` for both Peclet numbers (with `T` scaled by
  `Pe` the two problems would coincide in scaled time); for `Pe = 0.01` the
  mode has decayed by `exp(-pi^2 T/Pe)` and the run checks the stiff limit
  (`theta` close to 1).
"""
function homogeneous_expansion_variant!(p::CaseParameters, variant::AbstractString)
    p["variant"] = variant
    if variant == "smoke"
        p["grids"] = [8.0, 16.0]; p["step_counts"] = [64.0]
    elseif variant == "space"
        p["grids"] = [16.0, 32.0, 64.0]; p["step_counts"] = [1024.0]
    elseif variant == "time"
        p["grids"] = [16.0]; p["step_counts"] = [64.0, 128.0, 256.0, 512.0]
    elseif variant == "stiff"
        p["Pe"] = 1e-3; p["grids"] = [16.0]; p["step_counts"] = [32.0, 64.0, 128.0, 256.0]
    elseif variant == "diffusion"
        p["grids"] = [16.0, 32.0]; p["step_counts"] = [16.0, 32.0, 64.0]; p["Pe_values"] = [1.0, 0.01]
    else
        throw(ArgumentError("Unknown variant $variant; use smoke, space, time, stiff or diffusion."))
    end
    return p
end

function _expansion_models(p::CaseParameters, N::Integer; Pe=p["Pe"])
    return FSIModels(
        growth_source=SaturatingResourceGrowth(p["Da_g"], p["K_G"]),
        resource_consumption=SaturatingResourceConsumption(p["Da_c"], p["K_C"]),
        viscosity=ConstantViscosity(1 / p["Re"]),
        diffusivity=ConstantDiffusivity(1 / Pe),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=PirozzoliUWCDIPhaseField(N; delta_normal=p["delta_normal"]),
    )
end

"""
    build_homogeneous_expansion(p, ref; N, steps) -> (sim, initialization)

The homogeneous expansion on an `N x N` grid with `steps` equal steps over
`[0, T]`. The inflow data on `Gamma` (never used, since the flow leaves
everywhere) are those of the exact solution: `phi_in = 1`,
`sigma_in = diag(1/d, d)`, `c_in = c`; `p_Gamma = 0`; zero diffusive flux on
both boundaries. The initial velocity is `(0, g(0) y)` at the faces.
"""
function build_homogeneous_expansion(p::CaseParameters, ref::HomogeneousExpansionReference; N::Integer,
                                     steps::Integer)
    Re, Ca = p["Re"], p["Ca"]
    exact(t) = expansion_state(ref, t; Re=Re, Ca=Ca)
    boundary = OpenChannelBoundaryData(
        outlet_pressure=0.0, phi_inflow=1.0,
        sigma_inflow=(xx=(x, t) -> 1 / exact(t).d, yy=(x, t) -> exact(t).d, xy=0.0),
        resource_inflow=(x, t) -> exact(t).c,
    )
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    g0 = exact(0.0).g
    settings = ControllerSettings(dt_max=p["T"] / steps, cfl_target=Inf, max_rejections=0)
    return build_channel_simulation(p; N=N, boundary=boundary, models=_expansion_models(p, N),
        phi=ones(N, N), resource=fill(p["c0"], N, N),
        U=zeros(N + 1, N), V=[g0 * y for x in grid.x_p, y in grid.y_v],
        settings=settings, cfl_max=p["cfl_max"])
end

"""
    run_fixed_steps!(sim, T) -> NamedTuple

Advance to `T` and collect step statistics: status and message, steps,
rejections, the theta range and largest `dt lambda`, the largest balance
defects, the extreme indicator and resource values and the largest
constraint residual.
"""
function run_fixed_steps!(sim::Simulation, T::Real)
    stats = Dict{String,Float64}(
        "theta_min" => Inf, "theta_max" => -Inf, "dt_lambda_max" => 0.0,
        "phase_defect" => 0.0, "complement_defect" => 0.0, "mixture_defect" => 0.0, "resource_defect" => 0.0,
        "phi_min" => Inf, "phi_max" => -Inf, "resource_min" => Inf, "constraint" => 0.0,
        "log_tensor_max" => 0.0,
    )
    on_step = function (s, r, dt)
        stats["theta_min"] = min(stats["theta_min"], r.theta)
        stats["theta_max"] = max(stats["theta_max"], r.theta)
        stats["dt_lambda_max"] = max(stats["dt_lambda_max"], r.dt_lambda)
        stats["phase_defect"] = max(stats["phase_defect"], abs(r.phase_balance_defect))
        stats["complement_defect"] = max(stats["complement_defect"], abs(r.complement_balance_defect))
        stats["mixture_defect"] = max(stats["mixture_defect"], abs(r.mixture_balance_defect))
        stats["resource_defect"] = max(stats["resource_defect"], abs(r.resource_balance_defect))
        stats["phi_min"] = min(stats["phi_min"], r.minimum_phi, r.minimum_provisional_phi)
        stats["phi_max"] = max(stats["phi_max"], r.maximum_phi, r.maximum_provisional_phi)
        stats["resource_min"] = min(stats["resource_min"], r.minimum_resource, r.minimum_provisional_resource)
        stats["constraint"] = max(stats["constraint"], r.constraint_linf, r.provisional_constraint_linf)
        stats["log_tensor_max"] = max(stats["log_tensor_max"], r.maximum_log_tensor_norm)
        return nothing
    end
    elapsed = @elapsed status, message = advance!(sim, T; on_step=on_step)
    return (status=status, message=message, steps=sim.controller.steps, rejections=sim.controller.rejections,
            wall_seconds=elapsed, stats=stats)
end

"""
Errors of a homogeneous-expansion run against the exact solution at the
current time (maximum norms): `phi - 1`; the resource; `U`; `V - g y` at the
faces; the logarithm against `diag(-log d, log d)`; `sigma_yy - d`; the
diagnostic pressure against `p` at the cell centres; and the total resource
against `c`.
"""
function homogeneous_expansion_errors(sim::Simulation, ref::HomogeneousExpansionReference, p::CaseParameters)
    t = sim.controller.t
    e = expansion_state(ref, t; Re=p["Re"], Ca=p["Ca"])
    grid = sim.grid
    s = sim.state
    cache = predictor_corrector_cache(sim.work)
    V_exact = [e.g * y for x in grid.x_p, y in grid.y_v]
    p_exact = [e.pressure_coefficient * (1 - y^2) for x in grid.x_p, y in grid.y_p]
    pressure = diagnostic_pressure(s, t, sim.context, sim.work)
    errors = (
        phi = maximum(abs, s.phi .- 1),
        resource = maximum(abs, s.resource .- e.c),
        U = maximum(abs, s.U),
        V = maximum(abs, s.V .- V_exact),
        psi = max(maximum(abs, cache.psi_p .- e.psi_p), maximum(abs, cache.psi_q)),
        sigma_yy = maximum(abs, s.sigma_yy .- e.d),
        pressure = maximum(abs, pressure .- p_exact),
        total_resource = abs(cell_integral(s.resource, sim.metrics) - e.c),
    )
    state = max(errors.phi, errors.resource, errors.U, errors.V, errors.psi)
    return merge(errors, (state = state, d = e.d, c = e.c, g = e.g))
end

"""
Maximum-norm differences between a run and a semi-discrete reference on the
same grid: the state (indicator, logarithm, resource, velocity) and the
diagnostic pressure against `semidiscrete_pressure`.
"""
function semidiscrete_errors(sim::Simulation, z::SemidiscreteState)
    cache = predictor_corrector_cache(sim.work)
    s = sim.state
    t = sim.controller.t
    errors = (
        phi = maximum(abs, s.phi .- z.phi),
        psi = max(maximum(abs, cache.psi_p .- z.psi_p), maximum(abs, cache.psi_q .- z.psi_q)),
        resource = maximum(abs, s.resource .- z.resource),
        U = maximum(abs, s.U .- z.U),
        V = maximum(abs, s.V .- z.V),
        pressure = maximum(abs, diagnostic_pressure(s, t, sim.context, sim.work) .-
                                semidiscrete_pressure(sim.context, z, t)),
    )
    return merge(errors, (state = max(errors.phi, errors.psi, errors.resource, errors.U, errors.V),))
end

"""
    build_diffusion_control(p; N, steps, Pe, T) -> (sim, initialization)

The reduced diffusion problem: `phi = 1`, no growth or consumption, zero
velocity, zero diffusive flux on both boundaries, diffusivity `1/Pe` and the
initial cell averages of `1 + 0.9 cos(pi y)`, over `[0, T]` with `steps`
equal steps.
"""
function build_diffusion_control(p::CaseParameters; N::Integer, steps::Integer, Pe::Real, T::Real)
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    models = FSIModels(
        viscosity=ConstantViscosity(1 / p["Re"]),
        diffusivity=ConstantDiffusivity(1 / Pe),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=PirozzoliUWCDIPhaseField(N; delta_normal=p["delta_normal"]),
    )
    boundary = OpenChannelBoundaryData(outlet_pressure=0.0, phi_inflow=1.0, resource_inflow=1.0)
    settings = ControllerSettings(dt_max=T / steps, cfl_target=Inf, max_rejections=0)
    sim, init = build_channel_simulation(p; N=N, boundary=boundary, models=models,
        phi=ones(N, N), resource=diffusion_cosine_cell_averages(grid, 0.0; Pe=Pe),
        U=zeros(N + 1, N), V=zeros(N, N + 1), settings=settings, cfl_max=p["cfl_max"])
    return sim, init
end

"""Maximum and W-weighted L2 errors of the resource against the exact cell averages."""
function diffusion_control_errors(sim::Simulation, Pe::Real)
    exact = diffusion_cosine_cell_averages(sim.grid, sim.controller.t; Pe=Pe)
    difference = sim.state.resource .- exact
    return (resource_max = maximum(abs, difference), resource_l2 = cell_norm(difference, sim.metrics),
            velocity_max = max(maximum(abs, sim.state.U), maximum(abs, sim.state.V)),
            phi = maximum(abs, sim.state.phi .- 1))
end

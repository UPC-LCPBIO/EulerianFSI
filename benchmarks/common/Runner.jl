# Time-step controller and accumulated ledgers for
# StructurePreservingPredictorCorrector runs.

export ControllerSettings, ControllerState, Simulation, advance!, step_row, STEP_COLUMNS,
       REJECTION_COLUMNS, reset_ledger!, LEDGER_KEYS, select_time_step, build_channel_simulation,
       run_fixed_steps!, cavity_fixed_steps

"""
    ControllerSettings(; dt_max, cfl_target=0.5, elastic_wave_factor=0.0, elastic_modulus=0.0,
                       max_rejections=30)

Step selection of `advance!`. The candidate step is the smallest of

- `dt_max`;
- `cfl_target / rate`, where `rate * dt` is the transport Courant number of
  the velocity at the start of the step (`cfl_target = Inf` disables it);
- `elastic_wave_factor * h_min / c_e` with the elastic wave speed
  `c_e = sqrt(elastic_modulus * max(phi))` (`elastic_wave_factor = 0`
  disables it).

The interval to the next target time is then divided into equal steps no
longer than the candidate, so that targets are reached exactly. The
admissibility of each step is decided by the scheme (both Courant tests); an
inadmissible step is retried with half the step, at most `max_rejections`
times. These limits are numerical controls, not stability theorems.
"""
Base.@kwdef struct ControllerSettings
    dt_max::Float64
    cfl_target::Float64 = 0.5
    elastic_wave_factor::Float64 = 0.0
    elastic_modulus::Float64 = 0.0
    max_rejections::Int = 30
end

"""Mutable controller state: time, counters and the index of the next output."""
Base.@kwdef mutable struct ControllerState
    t::Float64 = 0.0
    steps::Int = 0
    rejections::Int = 0
    output_index::Int = 1
    last_dt::Float64 = NaN
end

"""Names of the accumulated balance components (see `reset_ledger!`)."""
const LEDGER_KEYS = (
    "origin_time", "phase_change", "phase_production", "phase_outflow",
    "complement_production", "complement_outflow", "mixture_production", "mixture_outflow",
    "resource_change", "resource_source", "resource_consumption", "resource_advective_outflow",
    "resource_diffusive_wall", "resource_diffusive_outlet",
    "sum_abs_phase_defect", "sum_abs_complement_defect", "sum_abs_resource_defect",
    "max_mixture_defect", "accepted_steps", "theta_above_half_steps",
)

"""
    Simulation

A run of `StructurePreservingPredictorCorrector`: the parameters, grid,
context, workspace and state, the controller, and the accumulated ledgers.
"""
mutable struct Simulation
    parameters::CaseParameters
    grid::Any
    metrics::Any
    context::Any
    work::Any
    state::FSIState
    settings::ControllerSettings
    controller::ControllerState
    ledger::Dict{String,Float64}
end

function Simulation(parameters, grid, metrics, context, work, state, settings; t0::Real=0.0)
    sim = Simulation(parameters, grid, metrics, context, work, state, settings,
                     ControllerState(t=Float64(t0)), Dict{String,Float64}())
    reset_ledger!(sim)
    return sim
end

"""
    reset_ledger!(sim)

Start the accumulated ledgers at the current time: after initialization or
after an external change of the state (an insertion), which is not a step of
the scheme. Each accepted step adds `dt/2` sums for the phase, complement and
mixture and the `theta`-weighted sums for the resource; the changes of
`<phi>` and `<c>` are accumulated from the same steps.
"""
function reset_ledger!(sim::Simulation)
    for key in LEDGER_KEYS
        sim.ledger[key] = 0.0
    end
    sim.ledger["origin_time"] = sim.controller.t
    return sim
end

function _accumulate!(ledger, report)
    L = report.ledger
    half = L.dt / 2
    ledger["phase_change"] += L.phase_integral[2] - L.phase_integral[1]
    ledger["phase_production"] += half * (L.phase_production[1] + L.phase_production[2])
    ledger["phase_outflow"] += half * (L.phase_outflow[1] + L.phase_outflow[2])
    ledger["complement_production"] += half * sum(L.growth_production[j] - L.phase_production[j] for j in 1:2)
    ledger["complement_outflow"] += half * sum(L.mixture_outflow[j] - L.phase_outflow[j] for j in 1:2)
    ledger["mixture_production"] += half * (L.growth_production[1] + L.growth_production[2])
    ledger["mixture_outflow"] += half * (L.mixture_outflow[1] + L.mixture_outflow[2])
    w = L.weights
    weighted(x) = L.dt * (w[1] * x[1] + w[2] * x[2])
    ledger["resource_change"] += L.resource_integral[2] - L.resource_integral[1]
    ledger["resource_source"] += weighted(L.resource_source)
    ledger["resource_consumption"] += weighted(L.consumption)
    ledger["resource_advective_outflow"] += weighted(L.resource_advective_outflow)
    ledger["resource_diffusive_wall"] += weighted(L.resource_diffusive_wall)
    ledger["resource_diffusive_outlet"] += weighted(L.resource_diffusive_outlet)
    ledger["sum_abs_phase_defect"] += abs(report.phase_balance_defect)
    ledger["sum_abs_complement_defect"] += abs(report.complement_balance_defect)
    ledger["sum_abs_resource_defect"] += abs(report.resource_balance_defect)
    ledger["max_mixture_defect"] = max(ledger["max_mixture_defect"], report.mixture_balance_defect)
    ledger["accepted_steps"] += 1
    report.theta > 0.5 && (ledger["theta_above_half_steps"] += 1)
    return ledger
end

"""Candidate step at the current state (before the equal division of the interval)."""
function select_time_step(sim::Simulation)
    s = sim.settings
    dt = s.dt_max
    rate = transport_cfl_number(sim.state.U, sim.state.V, 1.0, sim.metrics)
    if isfinite(s.cfl_target) && rate > 0
        dt = min(dt, s.cfl_target / rate)
    end
    if s.elastic_wave_factor > 0 && s.elastic_modulus > 0
        speed = sqrt(s.elastic_modulus * max(maximum(sim.state.phi), 0.0))
        h = min(minimum(sim.metrics.dx_c), minimum(sim.metrics.dy_c))
        speed > 0 && (dt = min(dt, s.elastic_wave_factor * h / speed))
    end
    return dt
end

"""
    advance!(sim, t_target; on_step, on_rejection, stop) -> (status, message)

Advance to `t_target` with accepted steps of the scheme. The interval is
divided into equal steps no longer than the candidate of `select_time_step`,
re-chosen after every accepted step, and the last step ends exactly at
`t_target`. An `InadmissibleTimeStep` is retried with half the step at most
`settings.max_rejections` times; every rejection is passed to
`on_rejection(sim, err, dt)` before the retry.

After each accepted step `on_step(sim, report, dt)` is called and then
`stop(sim, report)`, which returns `nothing` to continue or a reason string.

`status` is `:completed`, `:stopped` (by `stop`), or `:failed` (a step raised
a `DomainError`, an exhausted rejection sequence, or another error; the state
is the last accepted one, since the scheme commits steps atomically).
"""
function advance!(sim::Simulation, t_target::Real;
                  on_step=(sim, report, dt) -> nothing,
                  on_rejection=(sim, err, dt) -> nothing,
                  stop=(sim, report) -> nothing)
    target = Float64(t_target)
    ctl = sim.controller
    target >= ctl.t || throw(ArgumentError("The target time $target precedes the current time $(ctl.t)."))
    while ctl.t < target
        remaining = target - ctl.t
        candidate = select_time_step(sim)
        (isfinite(candidate) && candidate > 0) || return (:failed, "no admissible step candidate ($candidate)")
        n = max(1, ceil(Int, remaining / candidate * (1 - 1e-12)))
        dt = n == 1 ? remaining : remaining / n
        trial = dt
        rejections = 0
        report = nothing
        while true
            try
                report = integrate_step!(sim.state, ctl.t, trial, sim.context, sim.work)
                break
            catch err
                if err isa InadmissibleTimeStep && rejections < sim.settings.max_rejections
                    on_rejection(sim, err, trial)
                    rejections += 1
                    ctl.rejections += 1
                    trial *= 0.5
                    continue
                end
                message = sprint(showerror, err)
                return (:failed, message)
            end
        end
        ctl.t = (trial == remaining) ? target : ctl.t + trial
        ctl.steps += 1
        ctl.last_dt = trial
        _accumulate!(sim.ledger, report)
        on_step(sim, report, trial)
        reason = stop(sim, report)
        reason === nothing || return (:stopped, String(reason))
    end
    return (:completed, "")
end

"""Columns of the per-step table written by `step_row`."""
const STEP_COLUMNS = [
    "step", "time", "dt", "transport_cfl", "provisional_transport_cfl", "theta", "dt_lambda",
    "minimum_phi", "maximum_phi", "minimum_provisional_phi", "maximum_provisional_phi",
    "minimum_resource", "minimum_provisional_resource",
    "initial_constraint_linf", "provisional_constraint_linf", "constraint_linf",
    "phase_balance_defect", "complement_balance_defect", "mixture_balance_defect", "resource_balance_defect",
    "maximum_log_tensor_norm", "minimum_sigma_eigenvalue", "maximum_abs_sigma_determinant_error", "non_spd_cells",
    "mixture_outflow", "growth_production", "phase_outflow", "phase_production",
    "resource_consumption", "resource_advective_outflow", "resource_diffusive_wall", "resource_diffusive_outlet",
    "resource_source", "phase_integral", "resource_integral", "kinetic_energy", "rounding_allowance",
]

const REJECTION_COLUMNS = ["step", "time", "dt", "stage", "cfl", "limit", "reason"]

"""
One row of the per-step table: the step report, the endpoint ledger
components (stage averages with the weights of the step), and the kinetic
energy of the accepted velocity.
"""
function step_row(sim::Simulation, report, dt)
    L = report.ledger
    w = L.weights
    avg(x) = (x[1] + x[2]) / 2
    weighted(x) = w[1] * x[1] + w[2] * x[2]
    return (
        step = sim.controller.steps, time = sim.controller.t, dt = dt,
        transport_cfl = report.transport_cfl, provisional_transport_cfl = report.provisional_transport_cfl,
        theta = report.theta, dt_lambda = report.dt_lambda,
        minimum_phi = report.minimum_phi, maximum_phi = report.maximum_phi,
        minimum_provisional_phi = report.minimum_provisional_phi,
        maximum_provisional_phi = report.maximum_provisional_phi,
        minimum_resource = report.minimum_resource, minimum_provisional_resource = report.minimum_provisional_resource,
        initial_constraint_linf = report.initial_constraint_linf,
        provisional_constraint_linf = report.provisional_constraint_linf,
        constraint_linf = report.constraint_linf,
        phase_balance_defect = report.phase_balance_defect,
        complement_balance_defect = report.complement_balance_defect,
        mixture_balance_defect = report.mixture_balance_defect,
        resource_balance_defect = report.resource_balance_defect,
        maximum_log_tensor_norm = report.maximum_log_tensor_norm,
        minimum_sigma_eigenvalue = report.minimum_sigma_eigenvalue,
        maximum_abs_sigma_determinant_error = report.maximum_abs_sigma_determinant_error,
        non_spd_cells = report.non_spd_cells,
        mixture_outflow = L.mixture_outflow[3], growth_production = L.growth_production[3],
        phase_outflow = avg(L.phase_outflow), phase_production = avg(L.phase_production),
        resource_consumption = weighted(L.consumption),
        resource_advective_outflow = weighted(L.resource_advective_outflow),
        resource_diffusive_wall = weighted(L.resource_diffusive_wall),
        resource_diffusive_outlet = weighted(L.resource_diffusive_outlet),
        resource_source = weighted(L.resource_source),
        phase_integral = L.phase_integral[2], resource_integral = L.resource_integral[2],
        kinetic_energy = kinetic_energy(sim.state.U, sim.state.V, sim.context),
        rounding_allowance = 1024 * eps(Float64),
    )
end

"""
    build_channel_simulation(parameters; N, boundary, models, phi, resource, U, V,
                             psi_p=zeros, psi_q=zeros, settings, cfl_max=1.0,
                             max_rejections=settings.max_rejections, t0=0.0,
                             fluid_only=false)
        -> (sim, initialization)

Simulation of `StructurePreservingPredictorCorrector` on the unit x-periodic
channel with a uniform `N x N` grid, the scheme-owned `boundary` data and the
closures `models`; `fluid_only` selects the fluid-only configuration of the
scheme. The initial tensor is `exp(Psi)`; the initial velocity
`(U, V)` is a guess that is replaced by its compatible projection
(`make_velocity_compatible!`). `initialization` reports the constraint
residual after the projection and the `M`-norm and maximum of the change made
by the projection.
"""
function build_channel_simulation(parameters::CaseParameters; N::Integer, boundary, models,
                                  phi, resource, U, V, psi_p=zeros(N, N), psi_q=zeros(N, N),
                                  settings::ControllerSettings, cfl_max::Real=1.0,
                                  max_rejections::Integer=settings.max_rejections, t0::Real=0.0,
                                  fluid_only::Bool=false)
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
    scheme = StructurePreservingPredictorCorrector(boundary=boundary, cfl_max=cfl_max, max_rejections=max_rejections,
                                                   fluid_only=fluid_only; solver_scheme_keywords(parameters)...)
    context = build_imex_context(metrics, models; numerics=IMEXNumerics(scheme=scheme))
    work = allocate_imex_workspace(metrics)
    sxx, syy, sxy = zeros(N, N), zeros(N, N), zeros(N, N)
    sigma_from_psi!(sxx, syy, sxy, psi_p, psi_q)
    Ug = Float64.(U)
    Ug[end, :] .= Ug[1, :]
    state = FSIState(Ug, Float64.(V), Float64.(phi), Float64.(resource), sxx, syy, sxy)
    guess_U, guess_V = copy(state.U), copy(state.V)
    result = make_velocity_compatible!(state, context, work)
    change_U, change_V = state.U .- guess_U, state.V .- guess_V
    initialization = (
        constraint_linf = result.constraint_linf,
        projection_change_mass_norm = velocity_mass_norm(change_U, change_V, context),
        projection_change_max = max(maximum(abs, change_U), maximum(abs, change_V)),
    )
    sim = Simulation(parameters, grid, metrics, context, work, state, settings; t0=t0)
    return sim, initialization
end

"""Controller of a run with `steps` equal steps over `[0, T]` and no retry."""
cavity_fixed_steps(T::Real, steps::Integer) = ControllerSettings(dt_max=T / steps, cfl_target=Inf, max_rejections=0)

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

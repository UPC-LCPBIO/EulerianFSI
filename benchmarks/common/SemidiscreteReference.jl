# Fixed-grid reference solutions of the semi-discrete system of
# StructurePreservingPredictorCorrector, for temporal refinement studies.

export SemidiscreteState, semidiscrete_state, semidiscrete_reference, semidiscrete_fsi_state,
       semidiscrete_pressure, semidiscrete_errors, cavity_semidiscrete_errors

raw"""
    SemidiscreteState(phi, psi_p, psi_q, resource, U, V)

A state of the semi-discrete system: the indicator, the trace-free logarithm,
the resource and the MAC velocity.
"""
struct SemidiscreteState
    phi::Matrix{Float64}
    psi_p::Matrix{Float64}
    psi_q::Matrix{Float64}
    resource::Matrix{Float64}
    U::Matrix{Float64}
    V::Matrix{Float64}
end

"""The semi-discrete state of a simulation (with the authoritative logarithm of its workspace)."""
function semidiscrete_state(sim)
    cache = predictor_corrector_cache(sim.work)
    if cache.psi_valid
        p, q = cache.psi_p, cache.psi_q
    else
        p = similar(sim.state.phi)
        q = similar(sim.state.phi)
        for k in eachindex(p)
            p[k], q[k] = psi_from_sigma(sim.state.sigma_xx[k], sim.state.sigma_yy[k], sim.state.sigma_xy[k])
        end
    end
    s = sim.state
    return SemidiscreteState(copy(s.phi), copy(p), copy(q), copy(s.resource), copy(s.U), copy(s.V))
end

"""An `FSIState` with `sigma = exp(Psi)` of a semi-discrete state."""
function semidiscrete_fsi_state(z::SemidiscreteState)
    sxx, syy, sxy = similar(z.phi), similar(z.phi), similar(z.phi)
    sigma_from_psi!(sxx, syy, sxy, z.psi_p, z.psi_q)
    return FSIState(copy(z.U), copy(z.V), copy(z.phi), copy(z.resource), sxx, syy, sxy)
end

# Velocity layout and pressure operator of the scheme's operators, the
# classified operators of every configuration: the open channel and the
# partially open domains (D H invertible), and the closed domains (D H
# singular with the constants as kernel; mean-zero gauge).
_reference_velocity_vector(ops::ClassifiedMACOperators, U, V) = classified_velocity_vector(ops, U, V)
_reference_velocity_arrays!(U, V, ops::ClassifiedMACOperators, u) = classified_velocity_arrays!(U, V, ops, u)

_is_closed(ops::ClassifiedMACOperators) = isempty(ops.pressure_faces)

"""
Dense solver `(g, scale) -> p` of `D H p = g`. With `D H` invertible it is the
LU factorization of `D H`. On a closed domain it solves the system bordered
by `<1, p>_W = 0`, after checking `|<1, g>_W| <= 64 n eps scale`; an
incompatible `g` raises an `ArgumentError` (the multiplier never absorbs it).
"""
function _dense_pressure_solver(ops, D, H, W)
    nc = length(W)
    if _is_closed(ops)
        bordered = lu([Matrix(D * H) ones(nc); transpose(W) 0.0])
        return function (g, scale)
            defect = sum(W .* g)
            abs(defect) <= 64 * nc * eps(Float64) * scale || throw(ArgumentError(
                "Incompatible data on a closed domain: <1, g>_W = $defect (scale $scale)."
            ))
            return (bordered \ vcat(g, 0.0))[1:nc]
        end
    end
    DHf = lu(Matrix(D * H))
    return (g, scale) -> DHf \ g
end

raw"""
    semidiscrete_reference(context, z0, t0, T; substeps) -> SemidiscreteState

Solution at `T` of the semi-discrete system

    phi' = R,  Psi' = J,  m' = A m + s,  u' = E + L u - H p,  D u = G(phi, c),

from the compatible state `z0` at `t0`, by the classical Runge-Kutta method
with `substeps` equal steps applied to the reduced ODE. With the lift
`B = H (D H)^{-1}` (so that `D B = I`) and the projection `P = I - B D` onto
`ker D` along `ran H`, the velocity is written `u = v + B G(phi, c)` with
`v` in `ker D`, and `v' = P (E + L u)`: the pressure is eliminated exactly
and the constraint holds at every stage by construction.

The right-hand sides are those of `predictor_corrector_tendencies`, i.e. the
same semi-discrete equations as the scheme; only the time integrator differs.
`D H` is factorized densely, which is practical for grids up to about
`64 x 64`. Convergence of the reference in `substeps` must be checked by the
caller (e.g. by comparing with `2 substeps`).

On a closed domain (`ClosedDomainBoundaryData`) `D H` is singular and
`(D H)^{-1}` is the solution operator in the gauge `<1, p>_W = 0`, applied
to compatible data only: `D x` is compatible for every `x`, and `G = 0`
under the required `NoGrowth`. On a partially open domain
(`PartiallyOpenBoundaryData`) `D H` is invertible, as on the channel. In every
case the projection is the `M`-orthogonal projection onto `ker D` (`H p` is
`M`-orthogonal to `ker D`).
"""
function semidiscrete_reference(context, z0::SemidiscreteState, t0::Real, T::Real; substeps::Integer)
    substeps >= 1 || throw(ArgumentError("substeps must be positive."))
    metrics = context.metrics
    Nx, Ny = metrics.Nx, metrics.Ny
    m = Nx * Ny
    F0 = predictor_corrector_tendencies(z0.phi, z0.psi_p, z0.psi_q, z0.resource, z0.U, z0.V, t0, context)
    D = F0.D
    H = F0.H
    W = F0.cell_volume
    ops = context.scheme_operators
    solve = _dense_pressure_solver(ops, D, H, W)
    closed = _is_closed(ops)
    absD = abs.(D)
    lift(g) = H * solve(g, closed ? sum(W .* abs.(g)) : 0.0)
    project(x) = x .- H * solve(D * x, closed ? sum(W .* (absD * abs.(x))) : 0.0)
    function velocity_arrays(u)
        U = zeros(Nx + 1, Ny)
        V = zeros(Nx, Ny + 1)
        _reference_velocity_arrays!(U, V, ops, u)
        return U, V
    end
    function unpack(z)
        phi = reshape(z[1:m], Nx, Ny)
        p = reshape(z[m+1:2m], Nx, Ny)
        q = reshape(z[2m+1:3m], Nx, Ny)
        c = reshape(z[3m+1:4m] ./ W, Nx, Ny)
        return phi, p, q, c
    end
    function full_velocity(z, phi, c)
        G = zeros(Nx, Ny)
        growth_source!(G, context.models.growth_source, phi, c)
        return z[4m+1:end] .+ lift(vec(G))
    end
    function rhs(z, t)
        phi, p, q, c = unpack(z)
        u = full_velocity(z, phi, c)
        U, V = velocity_arrays(u)
        F = predictor_corrector_tendencies(phi, p, q, c, U, V, t, context)
        mass = W .* vec(c)
        return vcat(vec(F.R), vec(F.Jp), vec(F.Jq), F.A * mass .+ F.s, project(F.E .+ F.L * F.u))
    end
    u0 = _reference_velocity_vector(ops, z0.U, z0.V)
    z = vcat(vec(z0.phi), vec(z0.psi_p), vec(z0.psi_q), W .* vec(z0.resource), project(u0))
    k = (Float64(T) - Float64(t0)) / substeps
    t = Float64(t0)
    for _ in 1:substeps
        k1 = rhs(z, t)
        k2 = rhs(z .+ (k / 2) .* k1, t + k / 2)
        k3 = rhs(z .+ (k / 2) .* k2, t + k / 2)
        k4 = rhs(z .+ k .* k3, t + k)
        z = z .+ (k / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        t += k
    end
    phi, p, q, c = unpack(z)
    U, V = velocity_arrays(full_velocity(z, phi, c))
    return SemidiscreteState(copy(phi), copy(p), copy(q), copy(c), U, V)
end

raw"""
    semidiscrete_pressure(context, z, t) -> Matrix

Pressure of the semi-discrete system at the compatible state `z` and time
`t`. Differentiating `u = v + B G(phi, c)` along the solution and using
`u' = E + L u - H p` gives

    p = (D H)^{-1} [ D (E + L u) - G_phi R - G_c W^{-1} (A m + s) ],

with the partial derivatives of the growth law. This is the diagnostic
pressure of the scheme evaluated on the reference state, computed here from
`predictor_corrector_tendencies` and `growth_source_derivatives!`. On a
closed domain the pressure is the one with `<1, p>_W = 0`, from a dense
bordered solve after the compatibility check of `_dense_pressure_solver`.
"""
function semidiscrete_pressure(context, z::SemidiscreteState, t::Real)
    F = predictor_corrector_tendencies(z.phi, z.psi_p, z.psi_q, z.resource, z.U, z.V, t, context)
    W = F.cell_volume
    G_phi = similar(z.phi)
    G_c = similar(z.phi)
    growth_source_derivatives!(G_phi, G_c, context.models.growth_source, z.phi, z.resource)
    resource_rate = (F.A * (W .* vec(z.resource)) .+ F.s) ./ W
    acceleration = F.E .+ F.L * F.u
    a = vec(G_phi) .* vec(F.R)
    b = vec(G_c) .* resource_rate
    rhs = F.D * acceleration .- a .- b
    ops = context.scheme_operators
    if _is_closed(ops)
        scale = sum(W .* (abs.(F.D) * abs.(acceleration) .+ abs.(a) .+ abs.(b)))
        p = _dense_pressure_solver(ops, F.D, F.H, W)(rhs, scale)
    else
        p = Matrix(F.D * F.H) \ rhs
    end
    return reshape(p, size(z.phi))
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

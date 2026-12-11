# Domains assembled from classified boundary faces for the structure-preserving
# predictor-corrector: walls with prescribed tangential velocities and, in a
# partially open domain, openings made of pressure faces in any bounded side.
# Included in the TimeIntegrationIMEX module after
# StructurePreservingPredictorCorrector.jl and before the files of the concrete
# configurations (ClosedDomainPredictorCorrector.jl,
# PartiallyOpenPredictorCorrector.jl).

"""
Supertype of the boundary data of `StructurePreservingPredictorCorrector` on
domains assembled from classified boundary faces
(`ClassifiedBoundaryOperators`): [`ClosedDomainBoundaryData`](@ref), bounded by
walls only, and [`PartiallyOpenBoundaryData`](@ref), whose bounded sides may
contain openings. Both share one code path: the closed domain is the
case without openings.
"""
abstract type ClassifiedDomainBoundaryData <: PredictorCorrectorBoundaryData end

# Interface of the concrete configurations:
#   _classified_openings(boundary)              -> (bottom, top, left, right), each an opening or nothing
#   _classified_opening_samples(boundary, ops, metrics, t) -> samples of the openings, or nothing
# Both configurations store their wall data in the fields bottom_velocity,
# top_velocity, left_velocity, right_velocity, resource_bottom, resource_top,
# resource_left, resource_right and resource_source.

_classified_wall_velocities(b::ClassifiedDomainBoundaryData) = (
    bottom = b.bottom_velocity, top = b.top_velocity, left = b.left_velocity, right = b.right_velocity,
)
_classified_resource_sides(b::ClassifiedDomainBoundaryData) = (
    bottom = b.resource_bottom, top = b.resource_top, left = b.resource_left, right = b.resource_right,
)

"""
Face classes of the bounded sides, in the form accepted by
`ClassifiedMACGeometry`: walls everywhere, except the faces of the openings,
which are pressure faces, and those of the inlets, which are inlet faces.
"""
function _classified_face_classes(boundary::ClassifiedDomainBoundaryData, metrics::MeshMetrics)
    openings = _classified_openings(boundary)
    x_lines = _grid_lines(metrics.dx_c)
    y_lines = _grid_lines(metrics.dy_c)
    side_classes(side, lines) = begin
        opening = getfield(openings, side)
        opening === nothing && return :wall
        classes = fill(:wall, length(lines) - 1)
        classes[_opening_faces(opening, lines, "$side")] .= _opening_class(opening)
        classes
    end
    bottom, top = side_classes(:bottom, x_lines), side_classes(:top, x_lines)
    metrics.periodic_x && return (bottom = bottom, top = top)
    return (left = side_classes(:left, y_lines), right = side_classes(:right, y_lines), bottom = bottom, top = top)
end

function _build_predictor_corrector_operators(boundary::ClassifiedDomainBoundaryData, metrics::MeshMetrics)
    return build_classified_operators(ClassifiedMACGeometry(metrics; _classified_face_classes(boundary, metrics)...))
end

# ==============================================================================
# SAMPLES AND BOUNDARY CONDITIONS OF ONE EVALUATION
# ==============================================================================

"""Coordinates of the `n + 1` grid lines bounding `n` cells of widths `widths`, from 0."""
function _grid_lines(widths)
    lines = zeros(Float64, length(widths) + 1)
    for k in eachindex(widths)
        lines[k + 1] = lines[k] + widths[k]
    end
    return lines
end

_cell_centres(lines::Vector{Float64}) = [0.5 * (lines[k] + lines[k + 1]) for k in 1:(length(lines) - 1)]

function _evaluate_side_datum(data, s::Vector{Float64}, t::Float64, name::AbstractString, what::AbstractString)
    n = length(s)
    values = if data isa Number
        fill(Float64(data), n)
    elseif data isa AbstractVector
        length(data) == n || throw(DimensionMismatch("$name must have one value per $what ($n)."))
        Float64.(data)
    else
        applicable(data, s[1], t) || throw(ArgumentError("$name must be callable as $name(s, t)."))
        [Float64(data(s[k], t)) for k in 1:n]
    end
    all(isfinite, values) || throw(ArgumentError("$name must be finite at t = $t."))
    return values
end

"""
Samples of the boundary data of a classified domain at time `t`: the
tangential wall velocities at the vertices (`traces` in the layout of the
classified operators, and the Dirichlet vectors of the velocity boundary
conditions, with `Nx + 1` values along x), the Dirichlet resource data at the
face centres (`nothing` for zero diffusive flux), the samples of the openings
(`nothing` for a closed domain), the inflow resource values of the sides with
openings and the resource source.
"""
function _classified_samples(boundary::ClassifiedDomainBoundaryData, ops::ClassifiedMACOperators,
                             metrics::MeshMetrics, t::Float64)
    velocities = _classified_wall_velocities(boundary)
    resources = _classified_resource_sides(boundary)
    periodic = metrics.periodic_x
    x_lines = _grid_lines(metrics.dx_c)
    y_lines = _grid_lines(metrics.dy_c)
    x_vertices = periodic ? x_lines[1:end-1] : x_lines
    bottom = _evaluate_side_datum(velocities.bottom, x_vertices, t, "bottom_velocity", "vertex of the side")
    top = _evaluate_side_datum(velocities.top, x_vertices, t, "top_velocity", "vertex of the side")
    if periodic
        left = right = nothing
        traces = classified_tangential_traces(ops; bottom = bottom, top = top)
        bottom_bc, top_bc = vcat(bottom, bottom[1]), vcat(top, top[1])
    else
        left = _evaluate_side_datum(velocities.left, y_lines, t, "left_velocity", "vertex of the side")
        right = _evaluate_side_datum(velocities.right, y_lines, t, "right_velocity", "vertex of the side")
        traces = classified_tangential_traces(ops; bottom = bottom, top = top, left = left, right = right)
        bottom_bc, top_bc = bottom, top
    end
    x_centres = _cell_centres(x_lines)
    y_centres = _cell_centres(y_lines)
    function dirichlet(bc, s, name)
        bc isa Dirichlet || return nothing
        return _check_nonnegative(_evaluate_side_datum(bc.value, s, t, name, "face of the side"), name)
    end
    resource = (
        bottom = dirichlet(resources.bottom, x_centres, "resource_bottom"),
        top = dirichlet(resources.top, x_centres, "resource_top"),
        left = periodic ? nothing : dirichlet(resources.left, y_centres, "resource_left"),
        right = periodic ? nothing : dirichlet(resources.right, y_centres, "resource_right"),
    )
    openings = _classified_opening_samples(boundary, ops, metrics, t)
    return (
        bottom_velocity = bottom_bc,
        top_velocity = top_bc,
        left_velocity = left,
        right_velocity = right,
        traces = traces,
        resource_dirichlet = resource,
        openings = openings,
        resource_inflow = openings === nothing ? NamedTuple() : openings.resource_inflow,
        resource_source = _evaluate_resource_source(boundary.resource_source, metrics, t),
    )
end

_has_opening(samples, side::Symbol) = samples.openings !== nothing && getfield(samples.openings, side) !== nothing

"""
Velocity boundary conditions of one evaluation: the sampled tangential wall
velocities as Dirichlet vectors (zero at the vertices of the openings), zero
normal velocity on the sides without openings, and `AdvectiveOutflow(nothing)`
as the normal condition of a side with an opening, or `Dirichlet(nothing)` of
a side with an inlet, whose normal velocities are read from the velocity
arrays. The convection and the velocity gradient use only the tangential
entries.
"""
function _classified_velocity_conditions(samples, metrics::MeshMetrics)
    function normal(side)
        _has_opening(samples, side) || return Dirichlet(0.0)
        return getfield(samples.openings, side).kind === :inlet ? Dirichlet(nothing) : AdvectiveOutflow(nothing)
    end
    if metrics.periodic_x
        px = Periodic()
        U = BoundaryConditionSetup(px, px, Dirichlet(samples.bottom_velocity), Dirichlet(samples.top_velocity))
        V = BoundaryConditionSetup(px, px, normal(:bottom), normal(:top))
    else
        U = BoundaryConditionSetup(normal(:left), normal(:right), Dirichlet(samples.bottom_velocity),
                                   Dirichlet(samples.top_velocity))
        V = BoundaryConditionSetup(Dirichlet(samples.left_velocity), Dirichlet(samples.right_velocity),
                                   normal(:bottom), normal(:top))
    end
    return U, V
end

"""
Conditions of the transported scalars of one evaluation, `(bc_phi, bc_p, bc_q)`
for the indicator and the two log-tensor components: zero flux on the sides
without openings; on a side with an opening, the inflow indicator as
`AdvectiveOutflow` data and the inflow logarithm as Dirichlet data, one value
per face of the side. The wall faces of such a side carry zero normal
velocity, so their fluxes vanish whatever value they hold (zero is stored).
"""
function _classified_scalar_conditions(samples, metrics::MeshMetrics)
    zero_flux = Neumann(0.0)
    if samples.openings === nothing
        bc = metrics.periodic_x ? BoundaryConditionSetup(Periodic(), Periodic(), zero_flux, zero_flux) :
             BoundaryConditionSetup(zero_flux, zero_flux, zero_flux, zero_flux)
        return bc, bc, bc
    end
    o = samples.openings
    function side(name::Symbol, field::Symbol, wrap)
        (metrics.periodic_x && name in (:left, :right)) && return Periodic()
        opening = getfield(o, name)
        return opening === nothing ? zero_flux : wrap(getfield(opening, field))
    end
    setup(field, wrap) = BoundaryConditionSetup(side(:left, field, wrap), side(:right, field, wrap),
                                                side(:bottom, field, wrap), side(:top, field, wrap))
    return setup(:phi_side, AdvectiveOutflow), setup(:psi_p_side, Dirichlet), setup(:psi_q_side, Dirichlet)
end

"""Largest magnitude of the resource boundary data sampled at one freeze."""
function _pc_resource_data_scale(::ClassifiedDomainBoundaryData, samples)
    scale = 0.0
    for values in samples.resource_dirichlet
        values === nothing || (scale = max(scale, maximum(abs, values)))
    end
    if samples.openings !== nothing
        for side in (:bottom, :top, :left, :right)
            opening = getfield(samples.openings, side)
            opening === nothing || (scale = max(scale, maximum(abs, opening.resource)))
        end
    end
    return scale
end

# ==============================================================================
# EVALUATIONS AT A FREEZE
# ==============================================================================

"""
Explicit acceleration of a classified domain, `E = -C_h(u) + G_face u + D_h(T)
+ f(t) + l + E_Gamma`, on the free faces. Interior faces use the convection and
the stress divergence of the repository, the body force and the affine viscous
load `l` of the wall velocities. A pressure face uses the half-cell row of
`ClassifiedBoundaryOperators.classified_open_face_acceleration` (normal
momentum flux and `G u`), the stress divergence and the body force at the face,
and the traction load `E_Gamma` of the opening data
(`classified_traction_load`); a closed domain has no such row.
"""
function _pc_classified_explicit_acceleration(phi, psi_p, psi_q, G, nu, U, V, t::Float64, bc_U, bc_V,
                                              viscous_load, openings, context::IMEXContext)
    metrics = context.metrics
    models = context.models
    ops = context.scheme_operators
    Nx, Ny = metrics.Nx, metrics.Ny

    Cu, Cv = conservative_convection(U, V, metrics, bc_U, bc_V)
    Txx, Tyy, Txy = _pc_cell_stress(phi, psi_p, psi_q, G, nu, models.elastic_stress)
    Su, Sv = symmetric_stress_divergence(Txx, Tyy, Txy, metrics)
    fu = zeros(Float64, Nx + 1, Ny)
    fv = zeros(Float64, Nx, Ny + 1)
    body_force!(fu, fv, models.body_force, t, metrics)

    Eu = zeros(Float64, Nx + 1, Ny)
    Ev = zeros(Float64, Nx, Ny + 1)
    @inbounds for j in 1:Ny, i in 1:Nx
        ops.xfree[i, j] > 0 || continue
        (!metrics.periodic_x && i == 1) && continue        # a pressure face of the left side, below
        im = metrics.periodic_x ? mod1(i - 1, Nx) : i - 1
        Gx = metrics.wL_c2fx[i] * G[im, j] + metrics.wR_c2fx[i] * G[i, j]
        Eu[i, j] = -Cu[i, j] + Gx * U[i, j] + Su[i, j] + fu[i, j]
    end
    metrics.periodic_x && (Eu[Nx + 1, :] .= Eu[1, :])
    @inbounds for j in 2:Ny, i in 1:Nx
        Gy = metrics.wB_c2fy[j] * G[i, j - 1] + metrics.wT_c2fy[j] * G[i, j]
        Ev[i, j] = -Cv[i, j] + Gy * V[i, j] + Sv[i, j] + fv[i, j]
    end
    if !isempty(ops.pressure_faces)
        rows = classified_open_face_acceleration(ops, U, V, G)
        traction = classified_traction_load(ops, nu, G, openings.pressure)
        @inbounds for k in eachindex(ops.pressure_faces)
            K = ops.pressure_cell[k]
            i = mod1(K, Nx)
            j = (K - i) ÷ Nx + 1
            side = ops.pressure_side[k]
            if side === :bottom || side === :top
                jf = side === :bottom ? 1 : Ny + 1
                Ev[i, jf] = rows[k] + Sv[i, jf] + fv[i, jf] + traction[k]
            else
                f = side === :left ? 1 : Nx + 1
                Eu[f, j] = rows[k] + Su[f, j] + fu[f, j] + traction[k]
            end
        end
    end
    return classified_velocity_vector(ops, Eu, Ev) .+ viscous_load
end

"""
All frozen quantities of one evaluation of a classified domain at the state
`(phi, Psi = (psi_p, psi_q), c, u = (U, V))` and time `t`. The boundary data
are sampled once, at `t`: the same wall samples enter the affine viscous load,
the convection and the velocity gradient, and the same opening samples enter
the donors of the transport, the resource operator and the traction load.
"""
function _pc_freeze(boundary::ClassifiedDomainBoundaryData, phi, psi_p, psi_q, resource, U, V, t::Float64,
                    context::IMEXContext; viscous = nothing, viscous_memo = nothing, scalar_memo = nothing)
    metrics = context.metrics
    models = context.models
    ops = context.scheme_operators
    Nx, Ny = metrics.Nx, metrics.Ny
    samples = _classified_samples(boundary, ops, metrics, t)
    bc_U, bc_V = _classified_velocity_conditions(samples, metrics)
    bc_phi, bc_p, bc_q = _classified_scalar_conditions(samples, metrics)

    G = zeros(Float64, Nx, Ny)
    growth_source!(G, models.growth_source, phi, resource)
    divergence_u = divergence(U, V, metrics)

    R = phase_field_rhs(models.phase_field_method, U, V, phi, divergence_u, metrics, bc_phi;
                        scalar_operators = scalar_memo)

    # The log tensor: transport and exact kinematics, or no tendency in the
    # fluid-only configuration (Psi = 0 throughout).
    fluid_only = context.numerics.scheme.fluid_only
    Jp = zeros(Float64, Nx, Ny)
    Jq = zeros(Float64, Nx, Ny)
    if !fluid_only
        du_dx, du_dy, dv_dx, dv_dy = velocity_gradient(U, V, metrics, bc_U, bc_V)
        transport_p = log_tensor_advection(psi_p, U, V, metrics, bc_p)
        transport_q = log_tensor_advection(psi_q, U, V, metrics, bc_q)
        @inbounds for k in eachindex(G)
            spherical = 0.5 * G[k]
            kp, kq = log_kinematic_tendency(
                Float64(psi_p[k]), Float64(psi_q[k]),
                du_dx[k] - spherical, du_dy[k], dv_dx[k], dv_dy[k] - spherical,
            )
            Jp[k] = transport_p[k] + psi_p[k] * divergence_u[k] + kp
            Jq[k] = transport_q[k] + psi_q[k] * divergence_u[k] + kq
        end
    end

    diffusivity = zeros(Float64, Nx, Ny)
    diffusivity_field!(diffusivity, models.diffusivity, phi, metrics)
    consumption = zeros(Float64, Nx, Ny)
    consumption_coefficient!(consumption, models.resource_consumption, phi, resource, metrics)
    fluid_only && _pc_check_fluid_evaluation(phi, samples, G, consumption, t)
    A, s = assemble_classified_resource_operator(
        ops, U, V, diffusivity, consumption;
        inflow=samples.resource_inflow,
        dirichlet=samples.resource_dirichlet,
        consumption_atol=_pc_consumption_allowance(models.resource_consumption, resource, metrics),
    )
    source_integral = 0.0
    if samples.resource_source !== nothing
        s = s .+ ops.cell_volume .* vec(samples.resource_source)
        source_integral = _cell_integral(samples.resource_source, metrics)
    end

    # `viscous = (nu, L)`, when given, must be the viscosity of this `phi` and
    # its viscous operator, already evaluated by the caller.
    if viscous === nothing
        nu = zeros(Float64, Nx, Ny)
        viscosity_field!(nu, models.viscosity, phi, metrics)
        L = memoized_viscous_operator(viscous_memo, ops, nu)
    else
        nu, L = viscous.nu, viscous.L
    end
    u = classified_velocity_vector(ops, U, V)
    # The normal velocities of the prescribed faces: zero on the walls, the
    # inlet face values of the velocity arrays (b at the time of the arrays).
    inlets = samples.openings !== nothing && samples.openings.inlets
    prescribed = inlets ? classified_prescribed_velocity(ops, U, V) : zeros(Float64, ops.nprescribed)
    viscous_load = classified_viscous_affine_load(ops, nu, prescribed, samples.traces)
    E = _pc_classified_explicit_acceleration(phi, psi_p, psi_q, G, nu, U, V, t, bc_U, bc_V, viscous_load,
                                             samples.openings, context)

    return (
        t = t,
        samples = samples,
        bc_phi = bc_phi,
        bc_U = bc_U,
        bc_V = bc_V,
        G = G,
        divergence = divergence_u,
        R = R,
        Jp = Jp,
        Jq = Jq,
        diffusivity = diffusivity,
        consumption = consumption,
        A = A,
        s = s,
        source_integral = source_integral,
        nu = nu,
        L = L,
        u = u,
        Lu = L * u,
        E = E,
        viscous_load = viscous_load,
    )
end

# ==============================================================================
# ALGEBRA OF THE CLASSIFIED OPERATORS
# ==============================================================================

function _pc_saddle_solve(ops::ClassifiedMACOperators, L, b::Float64, gamma::Float64, r::AbstractVector, g;
                          factorizations = nothing, role::Symbol = :saddle, closed_solver::Symbol = :bordered)
    solution = solve_classified_saddle(ops, L, b, gamma, r, vec(g); factorizations = factorizations, role = role,
                                       closed_solver = closed_solver)
    return solution.u, Float64(solution.multiplier)
end

_pc_viscous_operator(ops::ClassifiedMACOperators, nu, memo = nothing) = memoized_viscous_operator(memo, ops, nu)
_pc_velocity_vector(ops::ClassifiedMACOperators, U, V) = classified_velocity_vector(ops, U, V)
_pc_velocity_arrays!(U, V, ops::ClassifiedMACOperators, u) = classified_velocity_arrays!(U, V, ops, u)
_pc_velocity_arrays!(U, V, ops::ClassifiedMACOperators, u, b::AbstractVector) =
    classified_velocity_arrays!(U, V, ops, u, b)
_pc_constraint(G, ops::ClassifiedMACOperators, b::AbstractVector) = vec(G) .- ops.D_prescribed * b

# ==============================================================================
# INLETS
# ==============================================================================

"""A closed domain has no inlet."""
_classified_inlet_data(::ClassifiedDomainBoundaryData, ops, metrics::MeshMetrics, t::Float64, field::Symbol) = nothing

_pc_inlet_velocity(boundary::ClassifiedDomainBoundaryData, context::IMEXContext, t::Float64) =
    _classified_inlet_data(boundary, context.scheme_operators, context.metrics, t, :velocity)
_pc_inlet_acceleration(boundary::ClassifiedDomainBoundaryData, context::IMEXContext, t::Float64) =
    _classified_inlet_data(boundary, context.scheme_operators, context.metrics, t, :acceleration)

"""
Check that the velocity arrays carry the inlet data at time `t`: the normal
velocity of every inlet face equals `b(t)` up to
`64 eps (max |b(t)| + max(1, |t|) max |db/dt(t)|)`, the rounding of the data
and of the time level (a time computed as `t + dt` or set to an output time
may differ from the time of the stage that wrote the arrays by an ulp). A
velocity that does not carry the data at `t` is refused, not corrected.
"""
function _pc_check_inlet_state(boundary::ClassifiedDomainBoundaryData, U, V, t::Float64, context::IMEXContext)
    b = _pc_inlet_velocity(boundary, context, t)
    b === nothing && return nothing
    rate = _pc_inlet_acceleration(boundary, context, t)
    stored = classified_prescribed_velocity(context.scheme_operators, U, V)
    tolerance = 64 * eps(Float64) * (maximum(abs, b) + max(1.0, abs(t)) * maximum(abs, rate))
    k = argmax(abs.(stored .- b))
    abs(stored[k] - b[k]) <= tolerance || throw(ArgumentError(
        "$_PC_NAME: the velocity does not carry the inlet data at t = $t: a prescribed face has the normal " *
        "velocity $(stored[k]) where the inlet datum is $(b[k]) (tolerance $tolerance). Initialize the state " *
        "with make_velocity_compatible!(state, context, workspace; t = $t)."
    ))
    return nothing
end

"""
Diagnostic pressure of a classified domain. With an opening `D H` is
invertible and the pressure is unique. On a closed domain the pressure is
taken in the gauge `<1, p>_W = 0`: its right-hand side `D w - a - b`, with
`w = E + L u`, is compatible in exact arithmetic (`<1, D w>_W = 0` on a closed
domain, and the growth terms vanish under `NoGrowth`); its weighted sum is
checked against the rounding bound
`64 n eps sum_K W_K ((|D| |w|)_K + |a_K| + |b_K|)` before the bordered solve,
and an incompatible right-hand side raises an `ArgumentError` instead of being
absorbed by the gauge multiplier.
"""
function _pc_pressure_solve(ops::ClassifiedMACOperators, rhs, acceleration, other; factorizations = nothing)
    a, b = other
    scale = sum(ops.cell_volume .* (abs.(ops.D) * abs.(acceleration) .+ abs.(a) .+ abs.(b)))
    return solve_classified_pressure(ops, rhs; scale = scale, factorizations = factorizations).p
end

# ==============================================================================
# DIAGNOSTICS
# ==============================================================================

"""Integrated outward velocity through the boundary (the walls contribute zero)."""
_pc_boundary_velocity_flux(::ClassifiedDomainBoundaryData, ops, U, V, metrics::MeshMetrics) =
    classified_boundary_velocity_flux(ops, U, V).total

function _pc_resource_boundary_outflow(::ClassifiedDomainBoundaryData, ops, freeze, U, V, y, metrics::MeshMetrics)
    return classified_resource_boundary_transfers(
        ops, U, V, y, freeze.diffusivity;
        inflow=freeze.samples.resource_inflow, dirichlet=freeze.samples.resource_dirichlet,
    ).total
end

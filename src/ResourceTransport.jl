raw"""
    ResourceTransport

Explicit transport terms for a cell-centered scalar resource field on a
staggered MAC finite-difference grid.

The module discretizes the conservative advective term

-\nabla\cdot(c\mathbf{v})

with first-order upwinding at velocity faces. A pre-evaluated cell-centered
sink field may be supplied separately, giving the explicit contribution

\mathcal{R}_c = -\nabla\cdot(c\mathbf{v}) - \mathcal{C}.

Diffusion is intentionally not assembled here. It is represented by the
variable-coefficient diffusion operator in `Operators.jl` and may therefore be
treated implicitly by the time integrator.

`ResourceTransport` contains no constitutive consumption law, diffusivity law,
growth law, phase-field dependence, or time integration. In particular, the
same material velocity used by the rest of the FSI solver is passed directly to
this module.

Boundary conditions require special care because advective inflow and diffusive
boundary data are not interchangeable. For first-order upwinding:

- periodic faces wrap to the opposite cell;
- outflow faces use the adjacent interior value;
- Dirichlet inflow faces use the prescribed boundary value directly;
- Neumann data do not determine an incoming advected state, so a nonzero
  Neumann inflow is rejected rather than silently extrapolating an exterior
  concentration.

This prevents the centered ghost construction commonly used for diffusion from
being incorrectly reused as an upwind inflow state.

For linearly implicit schemes, [`assemble_resource_mass_operator`](@ref)
assembles the complete frozen resource operator of an open channel
(advection, diffusion with harmonic face conductances, and linear
consumption) acting on the resource mass.
"""
module ResourceTransport

using SparseArrays
using ..BoundaryConditions
using ..MeshGeneration
using ..OpenChannelOperators: OpenChannelGeometry

export resource_advection,
       resource_explicit_rhs,
       assemble_resource_mass_operator

# ==============================================================================
# VALIDATION AND FIELD NORMALIZATION
# ==============================================================================

function _validate_scalar_field(c, metrics::MeshMetrics)
    expected = (metrics.Nx, metrics.Ny)
    size(c) == expected || throw(DimensionMismatch(
        "Resource field must have size $expected; received $(size(c))."
    ))
    return nothing
end

function _validate_velocity_fields(U, V, metrics::MeshMetrics)
    expected_U = (metrics.Nx + 1, metrics.Ny)
    expected_V = (metrics.Nx, metrics.Ny + 1)

    size(U) == expected_U || throw(DimensionMismatch(
        "U must have size $expected_U; received $(size(U))."
    ))
    size(V) == expected_V || throw(DimensionMismatch(
        "V must have size $expected_V; received $(size(V))."
    ))

    return nothing
end

function _validate_scalar_periodicity(
    metrics::MeshMetrics,
    bc_c::BoundaryConditionSetup,
)
    metrics.periodic_x == is_periodic_x(bc_c) || throw(ArgumentError(
        "Resource boundary conditions do not match MeshMetrics periodicity in x."
    ))
    metrics.periodic_y == is_periodic_y(bc_c) || throw(ArgumentError(
        "Resource boundary conditions do not match MeshMetrics periodicity in y."
    ))

    return nothing
end

function _sink_field(sink, metrics::MeshMetrics)
    if sink isa Number
        return fill(Float64(sink), metrics.Nx, metrics.Ny)
    end

    expected = (metrics.Nx, metrics.Ny)
    size(sink) == expected || throw(DimensionMismatch(
        "sink must be a scalar or have size $expected; received $(size(sink))."
    ))

    return Float64.(sink)
end

# ==============================================================================
# ADVECTIVE BOUNDARY STATES
# ==============================================================================

@inline function _x_boundary_state(
    c,
    velocity::Real,
    side::Symbol,
    j::Int,
    bc_c::BoundaryConditionSetup,
)
    Nx = size(c, 1)

    if side === :left
        bc = bc_c.left
        interior = c[1, j]
        inflow = velocity > 0.0
    elseif side === :right
        bc = bc_c.right
        interior = c[Nx, j]
        inflow = velocity < 0.0
    else
        throw(ArgumentError("x-boundary side must be :left or :right."))
    end

    # At zero normal speed the advective flux vanishes independently of the
    # selected state. Returning the interior value keeps this helper benign.
    velocity == 0.0 && return interior

    # Upwind outflow always originates from the adjacent interior cell.
    !inflow && return interior

    if bc isa Dirichlet
        return Float64(boundary_value(bc, j))
    elseif bc isa AdvectiveOutflow
        return Float64(backflow_value(bc, j))
    elseif bc isa Neumann
        throw(ArgumentError(
            "A Neumann resource condition on the $side boundary does not define " *
            "the incoming advected state. Prescribe Dirichlet data for advective inflow " *
            "or use AdvectiveOutflow(backflow_value) for a backflow-safe open boundary."
        ))
    elseif bc isa Periodic
        throw(ArgumentError(
            "Periodic x-boundary states must be handled by periodic wrapping."
        ))
    end

    error("Unsupported resource boundary condition $(typeof(bc)).")
end

@inline function _y_boundary_state(
    c,
    velocity::Real,
    side::Symbol,
    i::Int,
    bc_c::BoundaryConditionSetup,
)
    Ny = size(c, 2)

    if side === :bottom
        bc = bc_c.bottom
        interior = c[i, 1]
        inflow = velocity > 0.0
    elseif side === :top
        bc = bc_c.top
        interior = c[i, Ny]
        inflow = velocity < 0.0
    else
        throw(ArgumentError("y-boundary side must be :bottom or :top."))
    end

    velocity == 0.0 && return interior
    !inflow && return interior

    if bc isa Dirichlet
        return Float64(boundary_value(bc, i))
    elseif bc isa AdvectiveOutflow
        return Float64(backflow_value(bc, i))
    elseif bc isa Neumann
        throw(ArgumentError(
            "A Neumann resource condition on the $side boundary does not define " *
            "the incoming advected state. Prescribe Dirichlet data for advective inflow " *
            "or use AdvectiveOutflow(backflow_value) for a backflow-safe open boundary."
        ))
    elseif bc isa Periodic
        throw(ArgumentError(
            "Periodic y-boundary states must be handled by periodic wrapping."
        ))
    end

    error("Unsupported resource boundary condition $(typeof(bc)).")
end

# ==============================================================================
# FIRST-ORDER UPWIND FACE FLUXES
# ==============================================================================

function _x_advective_fluxes(U, c, metrics::MeshMetrics, bc_c::BoundaryConditionSetup)
    Nx, Ny = metrics.Nx, metrics.Ny
    flux_x = zeros(Float64, Nx + 1, Ny)

    @inbounds for j in 1:Ny
        if metrics.periodic_x
            u_face = U[1, j]
            c_left = c[Nx, j]
            c_right = c[1, j]
            flux_x[1, j] = u_face * (u_face >= 0.0 ? c_left : c_right)
        else
            u_face = U[1, j]
            boundary_state = _x_boundary_state(c, u_face, :left, j, bc_c)
            interior_state = c[1, j]
            flux_x[1, j] = u_face * (u_face >= 0.0 ? boundary_state : interior_state)
        end

        for i in 2:Nx
            u_face = U[i, j]
            c_left = c[i - 1, j]
            c_right = c[i, j]
            flux_x[i, j] = u_face * (u_face >= 0.0 ? c_left : c_right)
        end

        if metrics.periodic_x
            # The first and last MAC faces represent the same physical periodic
            # interface. Copying the flux enforces exact discrete telescoping.
            flux_x[Nx + 1, j] = flux_x[1, j]
        else
            u_face = U[Nx + 1, j]
            interior_state = c[Nx, j]
            boundary_state = _x_boundary_state(c, u_face, :right, j, bc_c)
            flux_x[Nx + 1, j] = u_face * (u_face >= 0.0 ? interior_state : boundary_state)
        end
    end

    return flux_x
end

function _y_advective_fluxes(V, c, metrics::MeshMetrics, bc_c::BoundaryConditionSetup)
    Nx, Ny = metrics.Nx, metrics.Ny
    flux_y = zeros(Float64, Nx, Ny + 1)

    @inbounds for i in 1:Nx
        if metrics.periodic_y
            v_face = V[i, 1]
            c_bottom = c[i, Ny]
            c_top = c[i, 1]
            flux_y[i, 1] = v_face * (v_face >= 0.0 ? c_bottom : c_top)
        else
            v_face = V[i, 1]
            boundary_state = _y_boundary_state(c, v_face, :bottom, i, bc_c)
            interior_state = c[i, 1]
            flux_y[i, 1] = v_face * (v_face >= 0.0 ? boundary_state : interior_state)
        end

        for j in 2:Ny
            v_face = V[i, j]
            c_bottom = c[i, j - 1]
            c_top = c[i, j]
            flux_y[i, j] = v_face * (v_face >= 0.0 ? c_bottom : c_top)
        end

        if metrics.periodic_y
            flux_y[i, Ny + 1] = flux_y[i, 1]
        else
            v_face = V[i, Ny + 1]
            interior_state = c[i, Ny]
            boundary_state = _y_boundary_state(c, v_face, :top, i, bc_c)
            flux_y[i, Ny + 1] = v_face * (v_face >= 0.0 ? interior_state : boundary_state)
        end
    end

    return flux_y
end

# ==============================================================================
# PUBLIC OPERATORS
# ==============================================================================

raw"""
    resource_advection(U, V, c, metrics, bc_c)

Return the explicit conservative advection contribution

-\nabla_h\cdot(c\mathbf{v})

for a cell-centered scalar `c` transported by face-centered MAC velocities
`U` and `V`.

The flux on each face is `v_n * c_upwind`, with first-order upwinding. At an
advective inflow, a `Dirichlet` boundary value is used directly as the incoming
state. `Neumann` inflow is rejected because a normal derivative does not specify
what scalar value enters the domain.
"""
function resource_advection(
    U,
    V,
    c,
    metrics::MeshMetrics,
    bc_c::BoundaryConditionSetup,
)
    _validate_velocity_fields(U, V, metrics)
    _validate_scalar_field(c, metrics)
    _validate_scalar_periodicity(metrics, bc_c)

    flux_x = _x_advective_fluxes(U, c, metrics, bc_c)
    flux_y = _y_advective_fluxes(V, c, metrics, bc_c)

    Nx, Ny = metrics.Nx, metrics.Ny
    rhs = zeros(Float64, Nx, Ny)

    @inbounds for j in 1:Ny, i in 1:Nx
        div_flux = (flux_x[i + 1, j] - flux_x[i, j]) / metrics.dx_c[i] +
                   (flux_y[i, j + 1] - flux_y[i, j]) / metrics.dy_c[j]
        rhs[i, j] = -div_flux
    end

    return rhs
end

raw"""
    resource_explicit_rhs(U, V, c, sink, metrics, bc_c)

Return the explicit resource contribution

-\nabla_h\cdot(c\mathbf{v}) - \mathcal{C},

where `sink` is a pre-evaluated cell-centered field `\mathcal{C}`. `sink` may
also be a scalar, in which case it is applied uniformly.

No constitutive law is evaluated in this function. Diffusion is likewise left
to `Operators.build_diffusion_operator` and the time integrator.
"""
function resource_explicit_rhs(
    U,
    V,
    c,
    sink,
    metrics::MeshMetrics,
    bc_c::BoundaryConditionSetup,
)
    advective_rhs = resource_advection(U, V, c, metrics, bc_c)
    sink_field = _sink_field(sink, metrics)
    return advective_rhs .- sink_field
end

# ==============================================================================
# CONSERVATIVE MASS OPERATOR OF AN OPEN CHANNEL
# ==============================================================================

_harmonic_mean(a, b) = 2 * a * b / (a + b)

function _check_boundary_data(data, n::Int, name::AbstractString)
    data === nothing && return nothing
    length(data) == n || throw(DimensionMismatch("$name must have $n values."))
    all(isfinite, data) || throw(ArgumentError("$name must be finite."))
    return nothing
end

raw"""
    assemble_resource_mass_operator(geometry_or_metrics, U, V, diffusivity, consumption;
                                    inflow_top, bottom_dirichlet=nothing,
                                    top_dirichlet=nothing, consumption_atol=0) -> (A, s)

Frozen resource operator of an x-periodic channel with a wall `Gamma_0` at the
bottom (`V[:, 1] = 0`) and an open boundary `Gamma` at the top, in mass form

\frac{\mathrm{d}m}{\mathrm{d}t} = A m + s,\qquad m_K = |K|\,c_K .

For an interior face `f` oriented from `K` to `K'`, with `Q = |f| u_{Kf}`,
`Q^+ = max(Q, 0)` and `Q^- = min(Q, 0)`, the integrated flux is

\Phi_f(y) = Q^+ y_K + Q^- y_{K'} + T_f (y_K - y_{K'}),\qquad
T_f = |f|\,\frac{2 D_K D_{K'}}{D_K + D_{K'}}\,\frac{1}{\delta_f},

where `delta_f` is the distance between the cell centres. On a boundary face
of `K` the outward flux is

\Phi_f(y) = Q^+ y_K + Q^- c_{\mathrm{in}} + T_f (y_K - c_D),

with `Q = 0` on `Gamma_0`, `c_in = inflow_top` on `Gamma`, and `T_f = 0` for
zero diffusive flux (`nothing`) or `T_f = |f| D_K/delta` with `delta` the
distance from the centre to the boundary for Dirichlet data
(`bottom_dirichlet`, `top_dirichlet`, one value per column). The consumption
`consumption[K] * y_K` is linear in `y` with a frozen coefficient (see
`TransportConstitutive.consumption_coefficient!`). The coefficient must be
non-negative, as at admissible states; values in `[-consumption_atol, 0)`
are accepted only as rounding-level departures, for which the caller
supplies the bound `consumption_atol >= 0`. Accepted values are used as
evaluated, without clipping; smaller values raise an `ArgumentError`.

`diffusivity` is the evaluated coefficient of the equation being solved, so a
scaling such as `1/Pe` enters only through it. For a non-negative consumption
coefficient and non-negative data, `A` has non-negative off-diagonal entries
and non-positive column sums, and `s >= 0`; every interior face contributes
opposite entries to the same column.
"""
function assemble_resource_mass_operator(
    metrics::MeshMetrics,
    U,
    V,
    diffusivity,
    consumption;
    kwargs...,
)
    return assemble_resource_mass_operator(OpenChannelGeometry(metrics), U, V, diffusivity, consumption; kwargs...)
end

function assemble_resource_mass_operator(
    geometry::OpenChannelGeometry,
    U,
    V,
    diffusivity,
    consumption;
    inflow_top::AbstractVector,
    bottom_dirichlet::Union{Nothing,AbstractVector}=nothing,
    top_dirichlet::Union{Nothing,AbstractVector}=nothing,
    consumption_atol::Real=0,
)
    Nx, Ny = geometry.Nx, geometry.Ny
    size(U) == (Nx + 1, Ny) || throw(DimensionMismatch("U must have size $((Nx + 1, Ny))."))
    size(V) == (Nx, Ny + 1) || throw(DimensionMismatch("V must have size $((Nx, Ny + 1))."))
    size(diffusivity) == (Nx, Ny) || throw(DimensionMismatch("diffusivity must have size $((Nx, Ny))."))
    size(consumption) == (Nx, Ny) || throw(DimensionMismatch("consumption must have size $((Nx, Ny))."))
    all(isfinite, U) && all(isfinite, V) || throw(ArgumentError("Face velocities must be finite."))
    all(x -> isfinite(x) && x > 0, diffusivity) || throw(ArgumentError(
        "The resource operator requires finite, strictly positive diffusivities."
    ))
    (isfinite(consumption_atol) && consumption_atol >= 0) || throw(ArgumentError(
        "consumption_atol must be finite and non-negative."
    ))
    all(x -> isfinite(x) && x >= -consumption_atol, consumption) || throw(ArgumentError(
        "The consumption coefficient must be finite and non-negative " *
        "(rounding allowance consumption_atol = $consumption_atol); " *
        "minimum = $(minimum(consumption))."
    ))
    all(iszero, view(V, :, 1)) || throw(ArgumentError(
        "The wall velocity V[:, 1] must vanish on Gamma_0."
    ))
    _check_boundary_data(inflow_top, Nx, "inflow_top")
    _check_boundary_data(bottom_dirichlet, Nx, "bottom_dirichlet")
    _check_boundary_data(top_dirichlet, Nx, "top_dirichlet")

    T = promote_type(eltype(U), eltype(V), eltype(diffusivity), eltype(consumption), eltype(geometry.dx_c))
    T = promote_type(T, eltype(inflow_top))
    bottom_dirichlet === nothing || (T = promote_type(T, eltype(bottom_dirichlet)))
    top_dirichlet === nothing || (T = promote_type(T, eltype(top_dirichlet)))

    nc = Nx * Ny
    cell(i, j) = i + (j - 1) * Nx
    volume(i, j) = geometry.dx_c[i] * geometry.dy_c[j]
    rows, cols, vals = Int[], Int[], T[]
    s = zeros(T, nc)
    entry!(r, c, v) = (push!(rows, r); push!(cols, c); push!(vals, v))

    # Interior face oriented from K to K2, flux area `area`, centre distance
    # `delta`, normal velocity `velocity` (positive from K to K2).
    function interior_face!(iK, jK, iK2, jK2, velocity, area, delta)
        K, K2 = cell(iK, jK), cell(iK2, jK2)
        Q = area * velocity
        Qp, Qm = max(Q, zero(Q)), min(Q, zero(Q))
        Tf = area * _harmonic_mean(diffusivity[iK, jK], diffusivity[iK2, jK2]) / delta
        WK, WK2 = volume(iK, jK), volume(iK2, jK2)
        entry!(K, K, -(Qp + Tf) / WK)
        entry!(K2, K, (Qp + Tf) / WK)
        entry!(K, K2, (Tf - Qm) / WK2)
        entry!(K2, K2, -(Tf - Qm) / WK2)
        return nothing
    end

    for j in 1:Ny, i in 1:Nx
        # x-face on the left of (i, j), from (i - 1, j) to (i, j), including
        # the periodic seam.
        interior_face!(mod1(i - 1, Nx), j, i, j, U[i, j], geometry.dy_c[j], geometry.dx_f[i])
        # y-face on the bottom of (i, j) for j > 1.
        j > 1 && interior_face!(i, j - 1, i, j, V[i, j], geometry.dx_c[i], geometry.dy_f[j])
    end

    for i in 1:Nx
        area = geometry.dx_c[i]
        # Gamma_0: Q = 0.
        K = cell(i, 1)
        if bottom_dirichlet !== nothing
            Tf = area * diffusivity[i, 1] / (geometry.dy_f[1] / 2)
            entry!(K, K, -Tf / volume(i, 1))
            s[K] += Tf * bottom_dirichlet[i]
        end
        # Gamma: outward normal velocity V[i, Ny + 1].
        K = cell(i, Ny)
        Q = area * V[i, Ny + 1]
        Qp, Qm = max(Q, zero(Q)), min(Q, zero(Q))
        Tf = top_dirichlet === nothing ? zero(T) : area * diffusivity[i, Ny] / (geometry.dy_f[Ny + 1] / 2)
        entry!(K, K, -(Qp + Tf) / volume(i, Ny))
        s[K] += -Qm * inflow_top[i]
        top_dirichlet === nothing || (s[K] += Tf * top_dirichlet[i])
    end

    for j in 1:Ny, i in 1:Nx
        entry!(cell(i, j), cell(i, j), -consumption[i, j])
    end

    return sparse(rows, cols, vals, nc, nc), s
end

end # module ResourceTransport

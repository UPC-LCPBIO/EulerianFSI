# Closed domains for the structure-preserving predictor-corrector: every
# bounded side is an impermeable wall with a prescribed tangential velocity.
# Included in the TimeIntegrationIMEX module after
# StructurePreservingPredictorCorrector.jl.

# ==============================================================================
# SCHEME-OWNED BOUNDARY DATA
# ==============================================================================

raw"""
    ClosedDomainBoundaryData(; bottom_velocity=0.0, top_velocity=0.0,
                             left_velocity=0.0, right_velocity=0.0,
                             resource_bottom=Neumann(0.0), resource_top=Neumann(0.0),
                             resource_left=Neumann(0.0), resource_right=Neumann(0.0),
                             resource_source=0.0)

Boundary data of a closed domain for `StructurePreservingPredictorCorrector`.
Every bounded side is an impermeable wall: its normal velocity vanishes and
its tangential velocity is prescribed (zero for a fixed wall). The domain is
either a cavity `[0, Lx] x [0, Ly]` bounded in both directions, or a channel
periodic in `x` between walls at `y = 0` and `y = Ly`; a periodic side takes
no data. No fluid crosses the boundary, so the integral of the growth rate
must vanish at all times, and the scheme requires `NoGrowth`. The pressure is
then determined up to a constant, which the gauge `sum_K |K| p_K = 0` fixes.

- `bottom_velocity`, `top_velocity`: tangential velocity `u` of the walls at
  `y = 0` and `y = Ly` at their vertices `x_{i-1/2}`.
- `left_velocity`, `right_velocity`: tangential velocity `v` of the walls at
  `x = 0` and `x = Lx` at their vertices `y_{j-1/2}` (cavity only).

  Each wall velocity is a number, a vector with one value per vertex of its
  side (`Nx + 1` along a bounded x-direction, `Nx` along a periodic one,
  `Ny + 1` on the left and right walls), or a callable `(s, t)` of the vertex
  coordinate `s` along the side (`x` on the bottom and top walls, `y` on the
  left and right walls, with the origin at the lower-left corner) and of the
  time.
- `resource_bottom`, `resource_top`, `resource_left`, `resource_right`: zero
  diffusive resource flux, `Neumann(0.0)`, or `Dirichlet(c_D)` with
  `c_D >= 0`: a number, one value per face of the side, or a callable
  `(s, t)` evaluated at the face centres.
- `resource_source`: prescribed volume source `S_c >= 0`, as in
  `OpenChannelBoundaryData`.

Static data are validated on construction and when the context is built;
callable data at every evaluation. Inadmissible data are refused, never
modified.

Sampling. Each evaluation of the scheme samples every wall velocity once, at
its own time and at the vertices of the side, and passes the same values to
the three operators that use them: the affine viscous load
(`ClassifiedBoundaryOperators.classified_viscous_affine_load`), and, as the
Dirichlet data of the tangential velocity, the conservative convection and
the velocity gradient of the log kinematics. The predictor evaluation uses
the data at `t^n` and the provisional evaluation those at `t^{n+1}`.

Corners. A corner vertex of a cavity ends two walls. The tangential velocity
of each wall there is its own velocity component (`u` for the bottom and top
walls, `v` for the left and right walls), sampled from that wall's datum at
the corner; a uniform lid speed `U` gives `u = U` at both top corners. The
corner values do not enter the viscous operator or its affine load (the
shear rate of a vertex between two walls involves no unknown and has a zero
row), nor the convection (the products at the corner vertices are used by no
interior row, and along a wall the tangential velocity multiplies the zero
normal velocity). They enter only the velocity gradient of the cell at the
corner, whose wall value is the mean of the two vertex values of its wall
face, and through it the log kinematics of that cell. A lid datum that
vanishes at the corners, such as `U L(x)` with `L(0) = L(Lx) = 0`, is
continuous with fixed side walls.
"""
struct ClosedDomainBoundaryData{B,T,L,R,CB,CT,CL,CR,S} <: PredictorCorrectorBoundaryData
    bottom_velocity::B
    top_velocity::T
    left_velocity::L
    right_velocity::R
    resource_bottom::CB
    resource_top::CT
    resource_left::CL
    resource_right::CR
    resource_source::S

    function ClosedDomainBoundaryData(;
        bottom_velocity = 0.0,
        top_velocity = 0.0,
        left_velocity = 0.0,
        right_velocity = 0.0,
        resource_bottom = Neumann(0.0),
        resource_top = Neumann(0.0),
        resource_left = Neumann(0.0),
        resource_right = Neumann(0.0),
        resource_source = 0.0,
    )
        for (name, data) in (
            ("bottom_velocity", bottom_velocity),
            ("top_velocity", top_velocity),
            ("left_velocity", left_velocity),
            ("right_velocity", right_velocity),
        )
            _validate_side_datum_form(data, name, "vertex")
        end
        for (bc, name) in (
            (resource_bottom, "resource_bottom"),
            (resource_top, "resource_top"),
            (resource_left, "resource_left"),
            (resource_right, "resource_right"),
        )
            if bc isa Dirichlet
                _validate_side_datum_form(bc.value, "$name value", "face")
                _is_static(bc.value) && _check_nonnegative(_static_values(bc.value), name)
            else
                _validate_resource_side(bc, name)
            end
        end
        _validate_resource_source_form(resource_source)
        return new{typeof(bottom_velocity),typeof(top_velocity),typeof(left_velocity),typeof(right_velocity),
                   typeof(resource_bottom),typeof(resource_top),typeof(resource_left),typeof(resource_right),
                   typeof(resource_source)}(
            bottom_velocity, top_velocity, left_velocity, right_velocity,
            resource_bottom, resource_top, resource_left, resource_right, resource_source,
        )
    end
end

function _validate_side_datum_form(data, name::AbstractString, location::AbstractString)
    if data isa Number
        isfinite(data) || throw(ArgumentError("$name must be finite."))
    elseif data isa AbstractVector
        all(x -> x isa Number && isfinite(x), data) || throw(ArgumentError("$name must contain finite numbers."))
    elseif !applicable(data, 0.0, 0.0)
        throw(ArgumentError(
            "$name must be a number, a vector with one value per $location of the side, or a callable (s, t)."
        ))
    end
    return nothing
end

_closed_wall_velocities(b::ClosedDomainBoundaryData) = (
    bottom = b.bottom_velocity, top = b.top_velocity, left = b.left_velocity, right = b.right_velocity,
)
_closed_resource_sides(b::ClosedDomainBoundaryData) = (
    bottom = b.resource_bottom, top = b.resource_top, left = b.resource_left, right = b.resource_right,
)

raw"""
    closed_domain_boundary_conditions(boundary::ClosedDomainBoundaryData, metrics) -> FSIBoundaryConditions

The boundary conditions of a closed domain in the form consumed by the
solver, derived from the scheme-owned `boundary` data. On every wall the
normal velocity is `Dirichlet(0.0)`, the tangential velocity
`Dirichlet(nothing)`, the `correction`, `phi` and `sigma` entries are
`Neumann(0.0)`, and the resource entry is `Neumann(0.0)` or
`Dirichlet(nothing)` as in `boundary`; a periodic direction is `Periodic()`
for every field. A `nothing` datum marks a value owned by `boundary`: the
scheme samples it at every evaluation, and any other code path that tries to
evaluate it raises an error instead of using a stale value.
"""
function closed_domain_boundary_conditions(boundary::ClosedDomainBoundaryData, metrics::MeshMetrics)
    normal = Dirichlet(0.0)
    tangential = Dirichlet(nothing)
    zero_flux = Neumann(0.0)
    resource(bc) = bc isa Dirichlet ? Dirichlet(nothing) : Neumann(0.0)
    if metrics.periodic_x
        px = Periodic()
        U = BoundaryConditionSetup(px, px, tangential, tangential)
        V = BoundaryConditionSetup(px, px, normal, normal)
        scalar = BoundaryConditionSetup(px, px, zero_flux, zero_flux)
        c = BoundaryConditionSetup(px, px, resource(boundary.resource_bottom), resource(boundary.resource_top))
    else
        U = BoundaryConditionSetup(normal, normal, tangential, tangential)
        V = BoundaryConditionSetup(tangential, tangential, normal, normal)
        scalar = BoundaryConditionSetup(zero_flux, zero_flux, zero_flux, zero_flux)
        c = BoundaryConditionSetup(resource(boundary.resource_left), resource(boundary.resource_right),
                                   resource(boundary.resource_bottom), resource(boundary.resource_top))
    end
    return FSIBoundaryConditions(U, V, scalar, scalar, c, (xx = scalar, yy = scalar, xy = scalar))
end

_predictor_corrector_boundary_conditions(boundary::ClosedDomainBoundaryData, metrics::MeshMetrics) =
    closed_domain_boundary_conditions(boundary, metrics)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

function _validate_closed_domain_geometry(metrics::MeshMetrics)
    refuse(reason) = throw(ArgumentError(
        "$_PC_NAME with ClosedDomainBoundaryData: $reason The verified closed configurations are a cavity " *
        "[0, Lx] x [0, Ly] bounded by walls on all four sides and a channel periodic in x between walls at " *
        "y = 0 and y = Ly, on a uniform grid of square cells (Lx/Nx = Ly/Ny) with Nx, Ny >= 3; other " *
        "configurations are not verified."
    ))
    metrics.periodic_y && refuse("the grid must be bounded in y.")
    Nx, Ny = metrics.Nx, metrics.Ny
    (Nx >= 3 && Ny >= 3) || refuse("the grid has $Nx x $Ny cells.")
    tolerance = 64 * eps(Float64)
    hx = metrics.Lx / Nx
    hy = metrics.Ly / Ny
    uniform(spacings, h) = all(x -> abs(x - h) <= tolerance * h, spacings)
    (uniform(metrics.dx_c, hx) && uniform(metrics.dx_f, hx) && uniform(metrics.dy_c, hy) && uniform(metrics.dy_f, hy)) ||
        refuse("the grid spacing is not uniform.")
    abs(hx - hy) <= tolerance * hx || refuse("the cells are not square ($hx x $hy).")
    return nothing
end

"""
Static data must fit the grid: vector wall velocities need one value per
vertex of their side and vector Dirichlet data one value per face; the sides
of a periodic direction take no data.
"""
function _validate_closed_domain_data(boundary::ClosedDomainBoundaryData, metrics::MeshMetrics)
    Nx, Ny = metrics.Nx, metrics.Ny
    periodic = metrics.periodic_x
    vertices = (bottom = periodic ? Nx : Nx + 1, top = periodic ? Nx : Nx + 1, left = Ny + 1, right = Ny + 1)
    faces = (bottom = Nx, top = Nx, left = Ny, right = Ny)
    velocities = _closed_wall_velocities(boundary)
    resources = _closed_resource_sides(boundary)
    for side in (:bottom, :top, :left, :right)
        datum = getfield(velocities, side)
        bc = getfield(resources, side)
        if periodic && side in (:left, :right)
            (datum isa Number && iszero(datum)) || throw(ArgumentError(
                "$_PC_NAME: the $side side is periodic and takes no wall velocity; $(side)_velocity must be 0."
            ))
            bc isa Neumann || throw(ArgumentError(
                "$_PC_NAME: the $side side is periodic and takes no resource data; resource_$side must be Neumann(0.0)."
            ))
            continue
        end
        if datum isa AbstractVector
            length(datum) == getfield(vertices, side) || throw(DimensionMismatch(
                "$(side)_velocity must have one value per vertex of the side ($(getfield(vertices, side)))."
            ))
        end
        if bc isa Dirichlet && bc.value isa AbstractVector
            length(bc.value) == getfield(faces, side) || throw(DimensionMismatch(
                "resource_$side must have one value per face of the side ($(getfield(faces, side)))."
            ))
        end
    end
    return nothing
end

function _validate_closed_domain_boundary_conditions(bcs::FSIBoundaryConditions, boundary::ClosedDomainBoundaryData,
                                                     metrics::MeshMetrics)
    expected = closed_domain_boundary_conditions(boundary, metrics)
    for (name, actual, wanted) in (
        ("U", bcs.U, expected.U),
        ("V", bcs.V, expected.V),
        ("correction", bcs.correction, expected.correction),
        ("phi", bcs.phi, expected.phi),
        ("resource", bcs.resource, expected.resource),
        ("sigma.xx", bcs.sigma.xx, expected.sigma.xx),
        ("sigma.yy", bcs.sigma.yy, expected.sigma.yy),
        ("sigma.xy", bcs.sigma.xy, expected.sigma.xy),
    )
        actual isa BoundaryConditionSetup || throw(ArgumentError(
            "Boundary conditions for $name must be a BoundaryConditionSetup."
        ))
        for side in (:left, :right, :bottom, :top)
            a, w = getproperty(actual, side), getproperty(wanted, side)
            a === w || throw(ArgumentError(
                "The $side boundary condition of $name is $a, but the closed-domain scheme requires $w. " *
                "Use closed_domain_boundary_conditions(boundary, metrics), which derives all boundary " *
                "conditions from the scheme's ClosedDomainBoundaryData."
            ))
        end
    end
    return nothing
end

function _validate_predictor_corrector_configuration(boundary::ClosedDomainBoundaryData, metrics, bcs, models, numerics)
    _validate_closed_domain_geometry(metrics)
    _validate_closed_domain_data(boundary, metrics)
    _validate_closed_domain_boundary_conditions(bcs, boundary, metrics)
    _validate_predictor_corrector_models(models, numerics)
    models.growth_source isa NoGrowth || throw(ArgumentError(
        "$_PC_NAME with ClosedDomainBoundaryData requires NoGrowth; received " *
        "$(typeof(models.growth_source)). No fluid crosses the walls, so the constraint D u = G is " *
        "solvable only if the integral of G vanishes at all times."
    ))
    return nothing
end

function _build_predictor_corrector_operators(::ClosedDomainBoundaryData, metrics::MeshMetrics)
    sides = metrics.periodic_x ? (bottom = :wall, top = :wall) :
            (left = :wall, right = :wall, bottom = :wall, top = :wall)
    return build_classified_operators(ClassifiedMACGeometry(metrics; sides...))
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
Samples of the closed-domain data at time `t`: the tangential wall
velocities at the vertices (`traces` in the layout of the classified
operators, and the Dirichlet vectors of the velocity boundary conditions, with
`Nx + 1` values along x), the Dirichlet resource data at the face centres
(`nothing` for zero diffusive flux) and the resource source.
"""
function _closed_domain_samples(boundary::ClosedDomainBoundaryData, ops::ClassifiedMACOperators, metrics::MeshMetrics,
                                t::Float64)
    periodic = metrics.periodic_x
    x_lines = _grid_lines(metrics.dx_c)
    y_lines = _grid_lines(metrics.dy_c)
    x_vertices = periodic ? x_lines[1:end-1] : x_lines
    bottom = _evaluate_side_datum(boundary.bottom_velocity, x_vertices, t, "bottom_velocity", "vertex of the side")
    top = _evaluate_side_datum(boundary.top_velocity, x_vertices, t, "top_velocity", "vertex of the side")
    if periodic
        left = right = nothing
        traces = classified_tangential_traces(ops; bottom = bottom, top = top)
        bottom_bc, top_bc = vcat(bottom, bottom[1]), vcat(top, top[1])
    else
        left = _evaluate_side_datum(boundary.left_velocity, y_lines, t, "left_velocity", "vertex of the side")
        right = _evaluate_side_datum(boundary.right_velocity, y_lines, t, "right_velocity", "vertex of the side")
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
        bottom = dirichlet(boundary.resource_bottom, x_centres, "resource_bottom"),
        top = dirichlet(boundary.resource_top, x_centres, "resource_top"),
        left = periodic ? nothing : dirichlet(boundary.resource_left, y_centres, "resource_left"),
        right = periodic ? nothing : dirichlet(boundary.resource_right, y_centres, "resource_right"),
    )
    return (
        bottom_velocity = bottom_bc,
        top_velocity = top_bc,
        left_velocity = left,
        right_velocity = right,
        traces = traces,
        resource_dirichlet = resource,
        resource_source = _evaluate_resource_source(boundary.resource_source, metrics, t),
    )
end

"""
Velocity boundary conditions of one evaluation: zero normal velocity on the
walls and the sampled tangential wall velocities as Dirichlet vectors.
"""
function _closed_domain_velocity_conditions(samples, metrics::MeshMetrics)
    normal = Dirichlet(0.0)
    if metrics.periodic_x
        px = Periodic()
        U = BoundaryConditionSetup(px, px, Dirichlet(samples.bottom_velocity), Dirichlet(samples.top_velocity))
        V = BoundaryConditionSetup(px, px, normal, normal)
    else
        U = BoundaryConditionSetup(normal, normal, Dirichlet(samples.bottom_velocity), Dirichlet(samples.top_velocity))
        V = BoundaryConditionSetup(Dirichlet(samples.left_velocity), Dirichlet(samples.right_velocity), normal, normal)
    end
    return U, V
end

"""Conditions of the transported scalars (indicator and log tensor): zero flux at every wall."""
function _closed_domain_scalar_conditions(metrics::MeshMetrics)
    zero_flux = Neumann(0.0)
    metrics.periodic_x && return BoundaryConditionSetup(Periodic(), Periodic(), zero_flux, zero_flux)
    return BoundaryConditionSetup(zero_flux, zero_flux, zero_flux, zero_flux)
end

function _pc_resource_data_scale(::ClosedDomainBoundaryData, samples)
    scale = 0.0
    for values in samples.resource_dirichlet
        values === nothing || (scale = max(scale, maximum(abs, values)))
    end
    return scale
end

# ==============================================================================
# EVALUATIONS AT A FREEZE
# ==============================================================================

"""
Explicit acceleration of a closed domain on the free (interior) faces,
`E = -C_h(u) + G_face u + D_h(T) + f(t) + l`, with the convection and the
stress divergence of the repository, the body force and the affine viscous
load `l` of the wall velocities. There is no open-boundary load.
"""
function _pc_closed_explicit_acceleration(phi, psi_p, psi_q, G, nu, U, V, t::Float64, bc_U, bc_V, viscous_load,
                                          context::IMEXContext)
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
        im = metrics.periodic_x ? mod1(i - 1, Nx) : i - 1
        Gx = metrics.wL_c2fx[i] * G[im, j] + metrics.wR_c2fx[i] * G[i, j]
        Eu[i, j] = -Cu[i, j] + Gx * U[i, j] + Su[i, j] + fu[i, j]
    end
    metrics.periodic_x && (Eu[Nx + 1, :] .= Eu[1, :])
    @inbounds for j in 2:Ny, i in 1:Nx
        Gy = metrics.wB_c2fy[j] * G[i, j - 1] + metrics.wT_c2fy[j] * G[i, j]
        Ev[i, j] = -Cv[i, j] + Gy * V[i, j] + Sv[i, j] + fv[i, j]
    end
    return classified_velocity_vector(ops, Eu, Ev) .+ viscous_load
end

"""
All frozen quantities of one evaluation of a closed domain at the state
`(phi, Psi = (psi_p, psi_q), c, u = (U, V))` and time `t`; the wall data are
sampled once, at `t`, and the same samples enter the affine viscous load,
the convection and the velocity gradient.
"""
function _pc_freeze(boundary::ClosedDomainBoundaryData, phi, psi_p, psi_q, resource, U, V, t::Float64,
                    context::IMEXContext)
    metrics = context.metrics
    models = context.models
    ops = context.scheme_operators
    Nx, Ny = metrics.Nx, metrics.Ny
    samples = _closed_domain_samples(boundary, ops, metrics, t)
    bc_U, bc_V = _closed_domain_velocity_conditions(samples, metrics)
    bc_phi = _closed_domain_scalar_conditions(metrics)

    G = zeros(Float64, Nx, Ny)
    growth_source!(G, models.growth_source, phi, resource)
    divergence_u = divergence(U, V, metrics)

    R = phase_field_rhs(models.phase_field_method, U, V, phi, divergence_u, metrics, bc_phi)

    du_dx, du_dy, dv_dx, dv_dy = velocity_gradient(U, V, metrics, bc_U, bc_V)
    transport_p = log_tensor_advection(psi_p, U, V, metrics, bc_phi)
    transport_q = log_tensor_advection(psi_q, U, V, metrics, bc_phi)
    Jp = zeros(Float64, Nx, Ny)
    Jq = zeros(Float64, Nx, Ny)
    @inbounds for k in eachindex(G)
        spherical = 0.5 * G[k]
        kp, kq = log_kinematic_tendency(
            Float64(psi_p[k]), Float64(psi_q[k]),
            du_dx[k] - spherical, du_dy[k], dv_dx[k], dv_dy[k] - spherical,
        )
        Jp[k] = transport_p[k] + psi_p[k] * divergence_u[k] + kp
        Jq[k] = transport_q[k] + psi_q[k] * divergence_u[k] + kq
    end

    diffusivity = zeros(Float64, Nx, Ny)
    diffusivity_field!(diffusivity, models.diffusivity, phi, metrics)
    consumption = zeros(Float64, Nx, Ny)
    consumption_coefficient!(consumption, models.resource_consumption, phi, resource, metrics)
    A, s = assemble_classified_resource_operator(
        ops, U, V, diffusivity, consumption;
        dirichlet=samples.resource_dirichlet,
        consumption_atol=_pc_consumption_allowance(models.resource_consumption, resource, metrics),
    )
    source_integral = 0.0
    if samples.resource_source !== nothing
        s = s .+ ops.cell_volume .* vec(samples.resource_source)
        source_integral = _cell_integral(samples.resource_source, metrics)
    end

    nu = zeros(Float64, Nx, Ny)
    viscosity_field!(nu, models.viscosity, phi, metrics)
    L = build_classified_viscous_operator(ops, nu)
    u = classified_velocity_vector(ops, U, V)
    viscous_load = classified_viscous_affine_load(ops, nu, zeros(Float64, ops.nprescribed), samples.traces)
    E = _pc_closed_explicit_acceleration(phi, psi_p, psi_q, G, nu, U, V, t, bc_U, bc_V, viscous_load, context)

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

function _pc_saddle_solve(ops::ClassifiedMACOperators, L, b::Float64, gamma::Float64, r::AbstractVector, g)
    solution = solve_classified_saddle(ops, L, b, gamma, r, vec(g))
    return solution.u, Float64(solution.multiplier)
end

_pc_viscous_operator(ops::ClassifiedMACOperators, nu) = build_classified_viscous_operator(ops, nu)
_pc_velocity_vector(ops::ClassifiedMACOperators, U, V) = classified_velocity_vector(ops, U, V)
_pc_velocity_arrays!(U, V, ops::ClassifiedMACOperators, u) = classified_velocity_arrays!(U, V, ops, u)

"""
Diagnostic pressure of a closed domain in the gauge `<1, p>_W = 0`. Its
right-hand side `D w - a - b`, with `w = E + L u`, is compatible in exact
arithmetic (`<1, D w>_W = 0` on a closed domain, and the growth terms vanish
under `NoGrowth`); its weighted sum is checked against the rounding bound
`64 n eps sum_K W_K ((|D| |w|)_K + |a_K| + |b_K|)` before the bordered solve,
and an incompatible right-hand side raises an `ArgumentError` instead of
being absorbed by the gauge multiplier.
"""
function _pc_pressure_solve(ops::ClassifiedMACOperators, rhs, acceleration, other)
    a, b = other
    scale = sum(ops.cell_volume .* (abs.(ops.D) * abs.(acceleration) .+ abs.(a) .+ abs.(b)))
    return solve_classified_pressure(ops, rhs; scale = scale).p
end

# ==============================================================================
# STATE VALIDATION AND DIAGNOSTICS
# ==============================================================================

function _validate_predictor_corrector_state(::ClosedDomainBoundaryData, state::FSIState, context::IMEXContext)
    metrics = context.metrics
    _validate_state(state, metrics)
    Nx, Ny = metrics.Nx, metrics.Ny
    (all(isfinite, state.U) && all(isfinite, state.V)) || throw(ArgumentError(
        "state.U and state.V must be finite."
    ))
    (all(iszero, view(state.V, :, 1)) && all(iszero, view(state.V, :, Ny + 1))) || throw(ArgumentError(
        "$_PC_NAME: the normal velocities of the walls y = 0 and y = Ly, state.V[:, 1] and " *
        "state.V[:, Ny + 1], must vanish."
    ))
    if metrics.periodic_x
        view(state.U, Nx + 1, :) == view(state.U, 1, :) || throw(ArgumentError(
            "$_PC_NAME: the periodic face state.U[Nx + 1, :] must equal state.U[1, :]."
        ))
    else
        (all(iszero, view(state.U, 1, :)) && all(iszero, view(state.U, Nx + 1, :))) || throw(ArgumentError(
            "$_PC_NAME: the normal velocities of the walls x = 0 and x = Lx, state.U[1, :] and " *
            "state.U[Nx + 1, :], must vanish."
        ))
    end
    return nothing
end

"""Integrated outward velocity through the walls (zero for zero normal velocities)."""
_pc_boundary_velocity_flux(::ClosedDomainBoundaryData, ops, U, V, metrics::MeshMetrics) =
    classified_boundary_velocity_flux(ops, U, V).total

function _pc_resource_boundary_outflow(::ClosedDomainBoundaryData, ops, freeze, U, V, y, metrics::MeshMetrics)
    return classified_resource_boundary_transfers(
        ops, U, V, y, freeze.diffusivity; dirichlet=freeze.samples.resource_dirichlet,
    ).total
end

"""
The outward resource transfers of a closed domain: no advective transfer
through the walls, the diffusive transfers through all Dirichlet walls under
`wall`, and no open boundary.
"""
function _pc_resource_boundary_transfers(::ClosedDomainBoundaryData, ops, freeze, U, V, y, metrics::MeshMetrics)
    transfers = classified_resource_boundary_transfers(
        ops, U, V, y, freeze.diffusivity; dirichlet=freeze.samples.resource_dirichlet,
    )
    return (advective = sum(values(transfers.advective)), wall = sum(values(transfers.diffusive)), outlet = 0.0)
end

"""The gauge multipliers of the two stage systems of a closed domain."""
_pc_ledger_extras(::ClosedDomainBoundaryData, gauge_provisional, gauge_endpoint) =
    (gauge_multiplier = (gauge_provisional, gauge_endpoint),)

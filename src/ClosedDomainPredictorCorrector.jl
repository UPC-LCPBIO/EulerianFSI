# Closed domains for the structure-preserving predictor-corrector: every
# bounded side is an impermeable wall with a prescribed tangential velocity.
# Included in the TimeIntegrationIMEX module after
# ClassifiedDomainPredictorCorrector.jl, which holds the code path shared with
# partially open domains.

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
struct ClosedDomainBoundaryData{B,T,L,R,CB,CT,CL,CR,S} <: ClassifiedDomainBoundaryData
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

"""A closed domain has no openings."""
_classified_openings(::ClosedDomainBoundaryData) = (bottom = nothing, top = nothing, left = nothing, right = nothing)
_classified_opening_samples(::ClosedDomainBoundaryData, ops, metrics::MeshMetrics, t::Float64) = nothing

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

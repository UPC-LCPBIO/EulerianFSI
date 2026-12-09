# Partially open domains for the structure-preserving predictor-corrector:
# walls with prescribed tangential velocities and openings (pressure faces) in
# any side of a cavity, or in the bottom and top sides of a channel periodic in
# x. Included in the TimeIntegrationIMEX module after
# ClassifiedDomainPredictorCorrector.jl and ClosedDomainPredictorCorrector.jl.

# ==============================================================================
# SCHEME-OWNED BOUNDARY DATA
# ==============================================================================

raw"""
    BoundaryOpening(intervals; pressure=0.0, phi_inflow=0.0,
                    sigma_inflow=(xx=1.0, yy=1.0, xy=0.0), resource_inflow=0.0)

An opening in a side of a [`PartiallyOpenBoundaryData`](@ref) domain: the
faces of the side inside `intervals` are open (pressure faces).

- `intervals`: one interval `(a, b)`, `a < b`, of the coordinate along the
  side (`x` on the bottom and top sides, `y` on the left and right sides,
  with origin at the lower-left corner of the domain), or a vector of
  disjoint intervals. Every endpoint must be a grid line: an opening is made
  of whole faces, and an endpoint between grid lines is refused, never
  rounded.
- `pressure`: pressure datum `p_f` on the faces of the opening.
- `phi_inflow`, `sigma_inflow`, `resource_inflow`: indicator `phi_in` in
  `[0, 1]`, structural tensor `sigma_in` (symmetric positive definite and
  unimodular to rounding, as a named tuple `(xx, yy, xy)`, converted to the
  trace-free logarithm in closed form) and resource `c_in >= 0` carried into
  the domain where the flow enters through a face of the opening. They are
  independent of the diffusive resource condition of the side.

Each datum is a number, a vector with one value per face of the opening (in
increasing coordinate along the side), or a callable `(s, t)` of that
coordinate, evaluated at the face centres and at the evaluation time. On the
opening the tangential velocity vanishes and the normal velocity is free.
Static data are validated on construction, vector lengths when the context is
built, callable data at every evaluation; inadmissible data are refused, never
modified.
"""
struct BoundaryOpening{P,F,S,C}
    intervals::Vector{NTuple{2,Float64}}
    pressure::P
    phi_inflow::F
    sigma_inflow::S
    resource_inflow::C

    function BoundaryOpening(
        intervals;
        pressure = 0.0,
        phi_inflow = 0.0,
        sigma_inflow = (xx = 1.0, yy = 1.0, xy = 0.0),
        resource_inflow = 0.0,
    )
        parsed = _parse_opening_intervals(intervals, "An opening")
        _validate_opening_datum_form(pressure, "pressure")
        sigma = _validate_inflow_data(phi_inflow, sigma_inflow, resource_inflow)
        return new{typeof(pressure),typeof(phi_inflow),typeof(sigma),typeof(resource_inflow)}(
            parsed, pressure, phi_inflow, sigma, resource_inflow,
        )
    end
end

"""Sorted, disjoint intervals `(a, b)`, `a < b`, of an opening or an inlet."""
function _parse_opening_intervals(intervals, what::AbstractString)
    list = intervals isa Tuple ? [intervals] : collect(intervals)
    isempty(list) && throw(ArgumentError("$what needs at least one interval (a, b)."))
    parsed = NTuple{2,Float64}[]
    for interval in list
        (length(interval) == 2 && all(x -> x isa Real && isfinite(x), interval)) || throw(ArgumentError(
            "Each interval of $(lowercase(what)) must be a pair (a, b) of finite numbers; received $interval."
        ))
        a, b = Float64(interval[1]), Float64(interval[2])
        a < b || throw(ArgumentError("An interval (a, b) of $(lowercase(what)) needs a < b; received ($a, $b)."))
        push!(parsed, (a, b))
    end
    sort!(parsed)
    for k in 2:length(parsed)
        parsed[k - 1][2] <= parsed[k][1] || throw(ArgumentError(
            "The intervals of $(lowercase(what)) must be disjoint; received $(parsed[k - 1]) and $(parsed[k])."
        ))
    end
    return parsed
end

"""
Form and static admissibility of the inflow data of an opening or an inlet;
returns `sigma_inflow` as a named tuple `(xx, yy, xy)`.
"""
function _validate_inflow_data(phi_inflow, sigma_inflow, resource_inflow)
    (hasproperty(sigma_inflow, :xx) && hasproperty(sigma_inflow, :yy) && hasproperty(sigma_inflow, :xy)) ||
        throw(ArgumentError("sigma_inflow must provide the components xx, yy and xy."))
    sigma = (xx = sigma_inflow.xx, yy = sigma_inflow.yy, xy = sigma_inflow.xy)
    for (name, data) in (
        ("phi_inflow", phi_inflow),
        ("sigma_inflow.xx", sigma.xx),
        ("sigma_inflow.yy", sigma.yy),
        ("sigma_inflow.xy", sigma.xy),
        ("resource_inflow", resource_inflow),
    )
        _validate_opening_datum_form(data, name)
    end
    _is_static(phi_inflow) && _check_phi_inflow(_static_values(phi_inflow))
    _is_static(resource_inflow) && _check_nonnegative(_static_values(resource_inflow), "resource_inflow")
    if all(_is_static, (sigma.xx, sigma.yy, sigma.xy))
        xx, yy, xy = _static_values(sigma.xx), _static_values(sigma.yy), _static_values(sigma.xy)
        for k in 1:max(length(xx), length(yy), length(xy))
            _psi_inflow_value(_pick(xx, k), _pick(yy, k), _pick(xy, k))
        end
    end
    return sigma
end

raw"""
    BoundaryInlet(intervals; velocity, acceleration=nothing, phi_inflow=0.0,
                  sigma_inflow=(xx=1.0, yy=1.0, xy=0.0), resource_inflow=0.0)

An inlet in a side of a [`PartiallyOpenBoundaryData`](@ref) domain: on the
faces of the side inside `intervals` the normal velocity is prescribed (the
faces are prescribed-velocity faces of the classified operators, class
`:inlet`), and no pressure datum is given there.

- `intervals`: as for [`BoundaryOpening`](@ref), whole faces of the side.
- `velocity`: the inward normal velocity `v_in` (positive into the domain).
  The normal velocity of a MAC face is its mean, the volume flux through the
  face divided by its length: a number is the mean of every face, a vector
  gives one mean per face of the inlet (in increasing coordinate along the
  side), and a callable `(s, t)` is averaged over each face by the
  four-point Gauss-Legendre rule. For a callable the face values are
  therefore quadrature approximations of the exact face means
  `|f|^{-1} int_f v_in(s, t) ds`: they coincide when `v_in(., t)` is a
  polynomial of degree at most 7 on the face, and otherwise differ by the
  quadrature error, of order `|f|^8` times the eighth derivative in `s`.
  On the side `x = 0` the face velocity is `U = v_in`, on `x = Lx`
  `U = -v_in`, on `y = 0` `V = v_in` and on `y = Ly` `V = -v_in`. These face
  values (the quadrature values for a callable) form the prescribed vector
  `b(t)` of the constraint `D u + D_P b(t) = G`. The scheme takes `b(t)` as
  its data: the constraint, the inlet fluxes of the step report and the
  discrete balances hold exactly for these face values, and the discrete
  inflow `sum_f |f| v_f(t)`, with `v_f` the inward face values (`b_f` up to
  the sign of the side), equals the exact inflow `int v_in ds` only up to
  the quadrature error.
- `acceleration`: the time derivative `dv_in/dt` of the velocity data, in
  the same forms and averaged by the same rule. The rule is linear and its
  nodes do not depend on `t`, so when the datum is the time derivative of
  `velocity` the face values are exactly `db/dt`, the derivative of the
  quadrature values `b(t)` themselves (not of the exact face means). It
  enters only the diagnostic pressure, through the term `D_P db/dt`, and the
  check of the incoming state. It is required when `velocity` is a callable
  (give `0.0` for a callable that does not depend on time); it is never
  approximated by differences of the velocity data. With a number or a
  vector `velocity` the data are steady and `acceleration` must be `nothing`
  or zero.
- `phi_inflow`, `sigma_inflow`, `resource_inflow`: the inflow data, as for
  `BoundaryOpening`, carried in where the flow enters through a face of the
  inlet (sampled at the face centres).

The tangential velocity on the inlet is the tangential wall velocity of the
side (`left_velocity` on the side `x = 0`, and so on), sampled at the
vertices; it need not vanish. The data are sampled at `t^n`, to check that
the incoming state carries `b(t^n)` on the inlet faces, and at `t^{n+1}`, for
the constraint of both stages and the face values of the new velocity.
"""
struct BoundaryInlet{U,A,F,S,C}
    intervals::Vector{NTuple{2,Float64}}
    velocity::U
    acceleration::A
    phi_inflow::F
    sigma_inflow::S
    resource_inflow::C

    function BoundaryInlet(
        intervals;
        velocity,
        acceleration = nothing,
        phi_inflow = 0.0,
        sigma_inflow = (xx = 1.0, yy = 1.0, xy = 0.0),
        resource_inflow = 0.0,
    )
        parsed = _parse_opening_intervals(intervals, "An inlet")
        _validate_opening_datum_form(velocity, "velocity")
        if _is_static(velocity)
            (acceleration === nothing || (_is_static(acceleration) && all(iszero, _static_values(acceleration)))) ||
                throw(ArgumentError(
                    "A number or vector inlet velocity is steady; its acceleration must be nothing or zero."
                ))
            acceleration = 0.0
        else
            acceleration === nothing && throw(ArgumentError(
                "A callable inlet velocity needs its time derivative as acceleration (a number, vector or " *
                "callable (s, t); 0.0 for data that do not depend on time). It is not approximated."
            ))
            _validate_opening_datum_form(acceleration, "acceleration")
        end
        sigma = _validate_inflow_data(phi_inflow, sigma_inflow, resource_inflow)
        return new{typeof(velocity),typeof(acceleration),typeof(phi_inflow),typeof(sigma),typeof(resource_inflow)}(
            parsed, velocity, acceleration, phi_inflow, sigma, resource_inflow,
        )
    end
end

const _OpeningData = Union{BoundaryOpening,BoundaryInlet}

"""Class of the faces of an opening (`:pressure`) or an inlet (`:inlet`)."""
_opening_class(::BoundaryOpening) = :pressure
_opening_class(::BoundaryInlet) = :inlet

function _validate_opening_datum_form(data, name::AbstractString)
    if data isa Number
        isfinite(data) || throw(ArgumentError("$name must be finite."))
    elseif data isa AbstractVector
        all(x -> x isa Number && isfinite(x), data) || throw(ArgumentError("$name must contain finite numbers."))
    elseif !applicable(data, 0.0, 0.0)
        throw(ArgumentError(
            "$name must be a number, a vector with one value per face of the opening, or a callable (x, t)."
        ))
    end
    return nothing
end

raw"""
    PartiallyOpenBoundaryData(; bottom_opening=nothing, top_opening=nothing,
                              left_opening=nothing, right_opening=nothing,
                              bottom_velocity=0.0, top_velocity=0.0,
                              left_velocity=0.0, right_velocity=0.0,
                              resource_bottom=Neumann(0.0), resource_top=Neumann(0.0),
                              resource_left=Neumann(0.0), resource_right=Neumann(0.0),
                              resource_source=0.0)

Boundary data of a partially open domain for
`StructurePreservingPredictorCorrector`: a cavity `[0, Lx] x [0, Ly]` bounded in
both directions, or a channel periodic in `x` between the sides `y = 0` and
`y = Ly`, whose boundary consists of walls, openings and inlets. A cavity may
have openings and inlets in any side (a channel driven by the pressure
difference between openings in the sides `x = 0` and `x = Lx`, or by an inlet
in the side `x = 0` with an opening in the side `x = Lx`, for example); a
periodic channel only in its bottom and top sides.

- `bottom_opening`, `top_opening`, `left_opening`, `right_opening`: a
  [`BoundaryOpening`](@ref), a [`BoundaryInlet`](@ref) or `nothing`, at most
  one per side. At least one `BoundaryOpening` is required: a domain without
  openings is a `ClosedDomainBoundaryData` domain, and a domain whose only
  openings are inlets is not supported (its pressure would need a gauge and
  its inflow a compatibility condition with the growth). The faces of an
  opening are pressure faces: the normal velocity is free, the tangential
  velocity vanishes, and the pressure datum and the inflow data of the
  opening apply. The faces of an inlet carry the prescribed normal velocity
  `b(t)` and the inflow data of the inlet; the constraint of every stage is
  `D u + D_P b(t) = G`.
- `bottom_velocity`, `top_velocity`, `left_velocity`, `right_velocity`:
  tangential velocity of the walls, as in `ClosedDomainBoundaryData` (a
  number, one value per vertex of the side, or a callable `(s, t)`). On a
  side with an opening it must vanish at every vertex of the opening,
  including the junctions with the walls; data that do not vanish there are
  refused.
- `resource_bottom`, `resource_top`, `resource_left`, `resource_right`: zero
  diffusive resource flux, `Neumann(0.0)`, or `Dirichlet(c_D)` with
  `c_D >= 0` on all faces of the side (walls and openings alike), as in
  `ClosedDomainBoundaryData`.
- `resource_source`: prescribed volume source `S_c >= 0`, as in
  `OpenChannelBoundaryData`.

Growth is admitted: with an opening the constraint `D u + D_P b = G` is
solvable for every growth field and every inlet velocity, the net outflow
through the openings and inlets equals the integral of `G` at every stage,
and the pressure needs no gauge. Inflow through part of an opening is
admitted and carries the inflow data of the opening.

Sampling. Each evaluation samples every datum once, at its own time: the wall
velocities enter the affine viscous load, the convection and the velocity
gradient (see `ClosedDomainBoundaryData`); the opening data enter the donors
of the transport (indicator, log tensor and resource) and the traction load
of the pressure faces. The predictor evaluation uses the data at `t^n` and the
provisional evaluation those at `t^{n+1}`. The inlet velocity is sampled at
`t^n` (check of the incoming state) and at `t^{n+1}` (constraint of both
stages); the evaluations read the inlet face values from the velocity arrays,
so the realized divergence `D u + D_P b`, the donors, the Courant numbers and
the ledgers of an evaluation all use the face values of its velocity.

Junctions and corners. A vertex between a wall face and an opening face of
the same side is an ordinary vertex of that side, with zero tangential
velocity. An opening may reach a corner of a cavity; the corner vertex then
carries zero tangential velocity of its side and the velocity of the
adjacent wall, or zero if the adjacent side is also open there.
"""
struct PartiallyOpenBoundaryData{OB,OT,OL,OR,B,T,L,R,CB,CT,CL,CR,S} <: ClassifiedDomainBoundaryData
    bottom_opening::OB
    top_opening::OT
    left_opening::OL
    right_opening::OR
    bottom_velocity::B
    top_velocity::T
    left_velocity::L
    right_velocity::R
    resource_bottom::CB
    resource_top::CT
    resource_left::CL
    resource_right::CR
    resource_source::S

    function PartiallyOpenBoundaryData(;
        bottom_opening = nothing,
        top_opening = nothing,
        left_opening = nothing,
        right_opening = nothing,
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
        openings = (("bottom_opening", bottom_opening), ("top_opening", top_opening),
                    ("left_opening", left_opening), ("right_opening", right_opening))
        for (name, opening) in openings
            (opening === nothing || opening isa _OpeningData) || throw(ArgumentError(
                "$name must be a BoundaryOpening, a BoundaryInlet or nothing."
            ))
        end
        all(o -> o[2] === nothing, openings) && throw(ArgumentError(
            "PartiallyOpenBoundaryData needs at least one opening; a domain bounded by walls only is a " *
            "ClosedDomainBoundaryData domain."
        ))
        any(o -> o[2] isa BoundaryOpening, openings) || throw(ArgumentError(
            "PartiallyOpenBoundaryData needs at least one BoundaryOpening (pressure faces): with inlets as " *
            "the only openings the pressure would need a gauge and the inlet flux a compatibility condition " *
            "with the growth, which is not supported."
        ))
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
        return new{typeof(bottom_opening),typeof(top_opening),typeof(left_opening),typeof(right_opening),
                   typeof(bottom_velocity),typeof(top_velocity),typeof(left_velocity),typeof(right_velocity),
                   typeof(resource_bottom),typeof(resource_top),typeof(resource_left),typeof(resource_right),
                   typeof(resource_source)}(
            bottom_opening, top_opening, left_opening, right_opening, bottom_velocity, top_velocity,
            left_velocity, right_velocity, resource_bottom, resource_top, resource_left, resource_right,
            resource_source,
        )
    end
end

_classified_openings(b::PartiallyOpenBoundaryData) =
    (bottom = b.bottom_opening, top = b.top_opening, left = b.left_opening, right = b.right_opening)

"""
The open channel as a partially open domain: walls at rest, an opening over
the whole side `y = Ly` (from the first to the last grid line of the side)
carrying the outlet pressure and the inflow data of `boundary`, the diffusive
resource conditions `resource_wall` on `y = 0` and `resource_outlet` on
`y = Ly`, and the resource source. Its data are evaluated at the same face
centres and with the same forms (number, vector per column, callable
`(x, t)`) as those of `boundary`, so that the open channel and this domain
define the same discrete scheme.
"""
function _partially_open_channel(boundary::OpenChannelBoundaryData, metrics::MeshMetrics)
    side = _grid_lines(metrics.dx_c)[end]
    opening = BoundaryOpening((0.0, side); pressure = boundary.outlet_pressure, phi_inflow = boundary.phi_inflow,
                              sigma_inflow = boundary.sigma_inflow, resource_inflow = boundary.resource_inflow)
    return PartiallyOpenBoundaryData(top_opening = opening, resource_bottom = boundary.resource_wall,
                                     resource_top = boundary.resource_outlet,
                                     resource_source = boundary.resource_source)
end

"""
Faces of a side (indices along the side, increasing) inside the intervals of
`opening`. Every interval endpoint must coincide with a grid line `lines[k]`
up to `64 eps` times the length of the side.
"""
function _opening_faces(opening::_OpeningData, lines::Vector{Float64}, side::AbstractString)
    length_side = lines[end]
    tolerance = 64 * eps(Float64) * length_side
    faces = Int[]
    for (a, b) in opening.intervals
        index(e) = findfirst(x -> abs(x - e) <= tolerance, lines)
        ia, ib = index(a), index(b)
        (ia === nothing || ib === nothing) && throw(ArgumentError(
            "$_PC_NAME: the opening interval ($a, $b) of the $side side must start and end on grid lines " *
            "within [0, $length_side]; an opening is made of whole faces."
        ))
        append!(faces, ia:(ib - 1))
    end
    return sort!(unique!(faces))
end

# ==============================================================================
# DERIVED BOUNDARY CONDITIONS
# ==============================================================================

raw"""
    partially_open_boundary_conditions(boundary::PartiallyOpenBoundaryData, metrics) -> FSIBoundaryConditions

The boundary conditions of a partially open domain in the form consumed by the
solver, derived from the scheme-owned `boundary` data. A side without an
opening carries the entries of `closed_domain_boundary_conditions`. A side
with an opening carries `Dirichlet(nothing)` for the tangential velocity,
`AdvectiveOutflow(nothing)` for the normal velocity, the indicator, the
structural tensor and the resource, and `Dirichlet(nothing)` for the
`correction` entry. A side with an inlet carries `Dirichlet(nothing)` for
both velocity components (the prescribed normal velocity and the tangential
wall velocity), `AdvectiveOutflow(nothing)` for the indicator, the structural
tensor and the resource, and `Neumann(0.0)` for the `correction` entry (no
pressure datum). A `nothing` datum marks a value owned by `boundary`: the
scheme samples it, face by face, at every evaluation, and any other code path
that tries to evaluate it raises an error instead of using a stale value. A
periodic direction is `Periodic()` for every field.
"""
function partially_open_boundary_conditions(boundary::PartiallyOpenBoundaryData, metrics::MeshMetrics)
    wall_normal = Dirichlet(0.0)
    tangential = Dirichlet(nothing)
    zero_flux = Neumann(0.0)
    open = AdvectiveOutflow(nothing)
    openings = _classified_openings(boundary)
    opened(side) = getfield(openings, side) !== nothing
    inlet(side) = getfield(openings, side) isa BoundaryInlet
    normal(side) = inlet(side) ? Dirichlet(nothing) : opened(side) ? open : wall_normal
    scalar(side) = opened(side) ? open : zero_flux
    correction(side) = (opened(side) && !inlet(side)) ? Dirichlet(nothing) : zero_flux
    resource(side, bc) = opened(side) ? open : bc isa Dirichlet ? Dirichlet(nothing) : zero_flux
    if metrics.periodic_x
        px = Periodic()
        U = BoundaryConditionSetup(px, px, tangential, tangential)
        V = BoundaryConditionSetup(px, px, normal(:bottom), normal(:top))
        corr = BoundaryConditionSetup(px, px, correction(:bottom), correction(:top))
        phi = BoundaryConditionSetup(px, px, scalar(:bottom), scalar(:top))
        c = BoundaryConditionSetup(px, px, resource(:bottom, boundary.resource_bottom),
                                   resource(:top, boundary.resource_top))
    else
        U = BoundaryConditionSetup(normal(:left), normal(:right), tangential, tangential)
        V = BoundaryConditionSetup(tangential, tangential, normal(:bottom), normal(:top))
        corr = BoundaryConditionSetup(correction(:left), correction(:right), correction(:bottom), correction(:top))
        phi = BoundaryConditionSetup(scalar(:left), scalar(:right), scalar(:bottom), scalar(:top))
        c = BoundaryConditionSetup(resource(:left, boundary.resource_left), resource(:right, boundary.resource_right),
                                   resource(:bottom, boundary.resource_bottom), resource(:top, boundary.resource_top))
    end
    return FSIBoundaryConditions(U, V, corr, phi, c, (xx = phi, yy = phi, xy = phi))
end

_predictor_corrector_boundary_conditions(boundary::PartiallyOpenBoundaryData, metrics::MeshMetrics) =
    partially_open_boundary_conditions(boundary, metrics)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

function _validate_partially_open_geometry(metrics::MeshMetrics)
    refuse(reason) = throw(ArgumentError(
        "$_PC_NAME with PartiallyOpenBoundaryData: $reason The verified partially open configurations are a " *
        "cavity [0, Lx] x [0, Ly] bounded by walls with openings and inlets in any side, and a channel " *
        "periodic in x with openings and inlets in the sides y = 0 and y = Ly, on a uniform grid of square " *
        "cells (Lx/Nx = Ly/Ny) with Nx, Ny >= 3; other configurations are not verified."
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

# Vertices of a side (1..Nx + 1 along a bounded side, 1..Nx along a periodic
# one) that bound a face of `faces`.
function _opening_vertices(faces::Vector{Int}, n::Int, periodic::Bool)
    vertices = Int[]
    for f in faces
        push!(vertices, f)
        push!(vertices, periodic ? mod1(f + 1, n) : f + 1)
    end
    return sort!(unique!(vertices))
end

"""
Static data must fit the grid: the openings and inlets consist of whole faces
of their side, vector data of an opening or an inlet have one value per face,
wall velocities and Dirichlet data as in a closed domain, and a static wall
velocity of a side with an opening (pressure faces) vanishes at the vertices
of the opening. The tangential velocity of an inlet is free.
"""
function _validate_partially_open_data(boundary::PartiallyOpenBoundaryData, metrics::MeshMetrics)
    Nx, Ny = metrics.Nx, metrics.Ny
    periodic = metrics.periodic_x
    lines = (bottom = _grid_lines(metrics.dx_c), top = _grid_lines(metrics.dx_c),
             left = _grid_lines(metrics.dy_c), right = _grid_lines(metrics.dy_c))
    vertices = (bottom = periodic ? Nx : Nx + 1, top = periodic ? Nx : Nx + 1, left = Ny + 1, right = Ny + 1)
    faces = (bottom = Nx, top = Nx, left = Ny, right = Ny)
    velocities = _classified_wall_velocities(boundary)
    resources = _classified_resource_sides(boundary)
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
    for (side, opening) in pairs(_classified_openings(boundary))
        opening === nothing && continue
        (periodic && side in (:left, :right)) && throw(ArgumentError(
            "$_PC_NAME: the $side side of a channel periodic in x is periodic and cannot have an opening."
        ))
        open_faces = _opening_faces(opening, getfield(lines, side), "$side")
        n_open = length(open_faces)
        specific = opening isa BoundaryInlet ?
            (("velocity", opening.velocity), ("acceleration", opening.acceleration)) :
            (("pressure", opening.pressure),)
        for (name, data) in (
            specific..., ("phi_inflow", opening.phi_inflow),
            ("sigma_inflow.xx", opening.sigma_inflow.xx), ("sigma_inflow.yy", opening.sigma_inflow.yy),
            ("sigma_inflow.xy", opening.sigma_inflow.xy), ("resource_inflow", opening.resource_inflow),
        )
            (data isa AbstractVector && length(data) != n_open) && throw(DimensionMismatch(
                "$(side)_opening.$name must have one value per face of the opening ($n_open)."
            ))
        end
        opening isa BoundaryInlet && continue
        datum = getfield(velocities, side)
        if _is_static(datum)
            values = _static_values(datum)
            n_side = side in (:bottom, :top) ? Nx : Ny
            for k in _opening_vertices(open_faces, n_side, periodic && side in (:bottom, :top))
                iszero(_pick(values, k)) || throw(ArgumentError(
                    "$_PC_NAME: the tangential velocity of the $side side must vanish at its vertex $k, " *
                    "which bounds a face of the opening; received $(_pick(values, k))."
                ))
            end
        end
    end
    return nothing
end

function _validate_partially_open_boundary_conditions(bcs::FSIBoundaryConditions, boundary::PartiallyOpenBoundaryData,
                                                      metrics::MeshMetrics)
    expected = partially_open_boundary_conditions(boundary, metrics)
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
                "The $side boundary condition of $name is $a, but the partially open scheme requires $w. " *
                "Use partially_open_boundary_conditions(boundary, metrics), which derives all boundary " *
                "conditions from the scheme's PartiallyOpenBoundaryData."
            ))
        end
    end
    return nothing
end

function _validate_predictor_corrector_configuration(boundary::PartiallyOpenBoundaryData, metrics, bcs, models, numerics)
    _validate_partially_open_geometry(metrics)
    _validate_partially_open_data(boundary, metrics)
    _validate_partially_open_boundary_conditions(bcs, boundary, metrics)
    _validate_predictor_corrector_models(models, numerics)
    return nothing
end

# ==============================================================================
# SAMPLES OF THE OPENINGS
# ==============================================================================

function _evaluate_opening_datum(data, x::Vector{Float64}, t::Float64, name::AbstractString)
    n = length(x)
    values = if data isa Number
        fill(Float64(data), n)
    elseif data isa AbstractVector
        length(data) == n || throw(DimensionMismatch("$name must have one value per face of the opening ($n)."))
        Float64.(data)
    else
        applicable(data, x[1], t) || throw(ArgumentError("$name must be callable as $name(x, t)."))
        [Float64(data(x[k], t)) for k in 1:n]
    end
    all(isfinite, values) || throw(ArgumentError("$name must be finite at t = $t."))
    return values
end

"""
Samples of the openings at time `t`. For each side with an opening: its faces
(indices along the side), the pressure datum, the inflow indicator, logarithm
and resource at the face centres of the opening, and the same inflow values
as vectors with one entry per face of the side (zero on the wall faces, whose
normal velocity vanishes), for the transport and resource operators. Also the
pressure data in the order of the pressure faces of the classified operators.
"""
function _classified_opening_samples(boundary::PartiallyOpenBoundaryData, ops::ClassifiedMACOperators,
                                     metrics::MeshMetrics, t::Float64)
    Nx, Ny = metrics.Nx, metrics.Ny
    x_centres = _cell_centres(_grid_lines(metrics.dx_c))
    y_centres = _cell_centres(_grid_lines(metrics.dy_c))
    function side_samples(side::Symbol, opening)
        opening === nothing && return nothing
        kind = opening isa BoundaryInlet ? :inlet : :pressure
        faces = findall(==(kind), getproperty(ops.geometry, side))
        along = side in (:bottom, :top)
        x = (along ? x_centres : y_centres)[faces]
        n_side = along ? Nx : Ny
        name = "$(side)_opening"
        pressure = kind === :pressure ? _evaluate_opening_datum(opening.pressure, x, t, "$name.pressure") :
                   zeros(Float64, length(x))
        phi = _check_phi_inflow(_evaluate_opening_datum(opening.phi_inflow, x, t, "$name.phi_inflow"))
        sxx = _evaluate_opening_datum(opening.sigma_inflow.xx, x, t, "$name.sigma_inflow.xx")
        syy = _evaluate_opening_datum(opening.sigma_inflow.yy, x, t, "$name.sigma_inflow.yy")
        sxy = _evaluate_opening_datum(opening.sigma_inflow.xy, x, t, "$name.sigma_inflow.xy")
        psi_p = zeros(Float64, length(x))
        psi_q = zeros(Float64, length(x))
        for k in eachindex(x)
            psi_p[k], psi_q[k] = _psi_inflow_value(sxx[k], syy[k], sxy[k])
        end
        resource = _check_nonnegative(_evaluate_opening_datum(opening.resource_inflow, x, t, "$name.resource_inflow"),
                                      "$name.resource_inflow")
        on_side(values) = (full = zeros(Float64, n_side); full[faces] .= values; full)
        return (
            kind = kind,
            faces = faces,
            pressure = pressure,
            phi = phi,
            psi_p = psi_p,
            psi_q = psi_q,
            resource = resource,
            pressure_side = on_side(pressure),
            phi_side = on_side(phi),
            psi_p_side = on_side(psi_p),
            psi_q_side = on_side(psi_q),
            resource_side = on_side(resource),
        )
    end
    sides = (
        bottom = side_samples(:bottom, boundary.bottom_opening),
        top = side_samples(:top, boundary.top_opening),
        left = side_samples(:left, boundary.left_opening),
        right = side_samples(:right, boundary.right_opening),
    )
    pressure = Float64[]
    for k in eachindex(ops.pressure_faces)
        side = ops.pressure_side[k]
        samples = getfield(sides, side)
        samples === nothing && throw(ArgumentError("$_PC_NAME: the $side side has no opening data."))
        K = ops.pressure_cell[k]
        i = mod1(K, Nx)
        push!(pressure, samples.pressure_side[side in (:bottom, :top) ? i : (K - i) ÷ Nx + 1])
    end
    inflow = Pair{Symbol,Vector{Float64}}[]
    for side in (:bottom, :top, :left, :right)
        samples = getfield(sides, side)
        samples === nothing || push!(inflow, side => samples.resource_side)
    end
    inlets = any(side -> getfield(sides, side) !== nothing && getfield(sides, side).kind === :inlet,
                 (:bottom, :top, :left, :right))
    return (bottom = sides.bottom, top = sides.top, left = sides.left, right = sides.right, pressure = pressure,
            resource_inflow = NamedTuple(inflow), inlets = inlets)
end

# The four-point Gauss-Legendre rule on [-1, 1].
const _GAUSS_LEGENDRE_4 = (
    nodes = (-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526),
    weights = (0.34785484513745385, 0.6521451548625461, 0.6521451548625461, 0.34785484513745385),
)

"""
Face means at time `t` of an inlet datum over the faces `faces` of a side
with grid lines `lines`: a number on every face, a vector as given (one value
per face of the inlet), a callable `(s, t)` averaged over each face by the
four-point Gauss-Legendre rule.
"""
function _inlet_face_means(data, lines::Vector{Float64}, faces::Vector{Int}, t::Float64, name::AbstractString)
    n = length(faces)
    values = if data isa Number
        fill(Float64(data), n)
    elseif data isa AbstractVector
        length(data) == n || throw(DimensionMismatch("$name must have one value per face of the inlet ($n)."))
        Float64.(data)
    else
        applicable(data, lines[1], t) || throw(ArgumentError("$name must be callable as $name(s, t)."))
        rule = _GAUSS_LEGENDRE_4
        means = zeros(Float64, n)
        for (k, f) in enumerate(faces)
            centre, half = 0.5 * (lines[f] + lines[f + 1]), 0.5 * (lines[f + 1] - lines[f])
            total = 0.0
            for m in 1:4
                total += rule.weights[m] * Float64(data(centre + half * rule.nodes[m], t))
            end
            means[k] = 0.5 * total
        end
        means
    end
    all(isfinite, values) || throw(ArgumentError("$name must be finite at t = $t."))
    return values
end

"""
The prescribed normal velocities of a partially open domain at time `t`
(`field = :velocity`, the vector `b(t)`) or their time derivatives
(`field = :acceleration`, `db/dt`), in the order of the prescribed faces of
the classified operators: the face values `U` or `V` of the inlet faces
(`v_in` on the sides `x = 0` and `y = 0`, `-v_in` on the sides `x = Lx` and
`y = Ly`) and zero on the walls. `nothing` for a domain without inlets.
"""
function _classified_inlet_data(boundary::PartiallyOpenBoundaryData, ops::ClassifiedMACOperators,
                                metrics::MeshMetrics, t::Float64, field::Symbol)
    openings = _classified_openings(boundary)
    any(side -> getfield(openings, side) isa BoundaryInlet, (:bottom, :top, :left, :right)) || return nothing
    Nx, Ny = metrics.Nx, metrics.Ny
    b = zeros(Float64, ops.nprescribed)
    for side in (:bottom, :top, :left, :right)
        inlet = getfield(openings, side)
        inlet isa BoundaryInlet || continue
        lines = _grid_lines(side in (:bottom, :top) ? metrics.dx_c : metrics.dy_c)
        faces = findall(==(:inlet), getproperty(ops.geometry, side))
        values = _inlet_face_means(getfield(inlet, field), lines, faces, t, "$(side)_opening.$field")
        inward = side in (:bottom, :left)
        for (k, f) in enumerate(faces)
            index = side === :left ? ops.xprescribed[1, f] : side === :right ? ops.xprescribed[Nx + 1, f] :
                    side === :bottom ? ops.yprescribed[f, 1] : ops.yprescribed[f, Ny + 1]
            b[index] = inward ? values[k] : -values[k]
        end
    end
    return b
end

# ==============================================================================
# STATE VALIDATION AND DIAGNOSTICS
# ==============================================================================

function _validate_predictor_corrector_state(::PartiallyOpenBoundaryData, state::FSIState, context::IMEXContext)
    metrics = context.metrics
    ops = context.scheme_operators
    _validate_state(state, metrics)
    Nx = metrics.Nx
    (all(isfinite, state.U) && all(isfinite, state.V)) || throw(ArgumentError(
        "state.U and state.V must be finite."
    ))
    # Wall faces carry zero normal velocity; the inlet faces carry the inlet
    # data, which are checked against the time of the step or evaluation.
    g = ops.geometry
    for j in axes(ops.xprescribed, 2), i in axes(ops.xprescribed, 1)
        ops.xprescribed[i, j] > 0 || continue
        (i == 1 ? g.left[j] : g.right[j]) === :wall || continue
        iszero(state.U[i, j]) || throw(ArgumentError(
            "$_PC_NAME: the normal velocity of the wall face state.U[$i, $j] must vanish."
        ))
    end
    for j in axes(ops.yprescribed, 2), i in axes(ops.yprescribed, 1)
        ops.yprescribed[i, j] > 0 || continue
        (j == 1 ? g.bottom[i] : g.top[i]) === :wall || continue
        iszero(state.V[i, j]) || throw(ArgumentError(
            "$_PC_NAME: the normal velocity of the wall face state.V[$i, $j] must vanish."
        ))
    end
    if metrics.periodic_x
        view(state.U, Nx + 1, :) == view(state.U, 1, :) || throw(ArgumentError(
            "$_PC_NAME: the periodic face state.U[Nx + 1, :] must equal state.U[1, :]."
        ))
    end
    return nothing
end

"""
The outward resource transfers of a partially open domain: the advective
transfer through the openings, and the diffusive transfers of the Dirichlet
sides through the wall faces (`wall`) and through the faces of the openings
(`outlet`).
"""
function _pc_resource_boundary_transfers(::PartiallyOpenBoundaryData, ops, freeze, U, V, y, metrics::MeshMetrics)
    transfers = classified_resource_boundary_transfers(
        ops, U, V, y, freeze.diffusivity;
        inflow=freeze.samples.resource_inflow, dirichlet=freeze.samples.resource_dirichlet,
    )
    return (advective = sum(values(transfers.advective)), wall = transfers.diffusive_wall,
            outlet = transfers.diffusive_open)
end

"""A partially open domain has no gauge: no ledger entries are added."""
_pc_ledger_extras(::PartiallyOpenBoundaryData, gauge_provisional, gauge_endpoint) = NamedTuple()

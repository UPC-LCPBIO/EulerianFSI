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
opening the tangential velocity vanishes and the normal velocity is free. Static data are validated on construction, vector
lengths when the context is built, callable data at every evaluation;
inadmissible data are refused, never modified.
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
        list = intervals isa Tuple ? [intervals] : collect(intervals)
        isempty(list) && throw(ArgumentError("An opening needs at least one interval (a, b)."))
        parsed = NTuple{2,Float64}[]
        for interval in list
            (length(interval) == 2 && all(x -> x isa Real && isfinite(x), interval)) || throw(ArgumentError(
                "Each interval of an opening must be a pair (a, b) of finite numbers; received $interval."
            ))
            a, b = Float64(interval[1]), Float64(interval[2])
            a < b || throw(ArgumentError("An opening interval (a, b) needs a < b; received ($a, $b)."))
            push!(parsed, (a, b))
        end
        sort!(parsed)
        for k in 2:length(parsed)
            parsed[k - 1][2] <= parsed[k][1] || throw(ArgumentError(
                "The intervals of an opening must be disjoint; received $(parsed[k - 1]) and $(parsed[k])."
            ))
        end
        (hasproperty(sigma_inflow, :xx) && hasproperty(sigma_inflow, :yy) && hasproperty(sigma_inflow, :xy)) ||
            throw(ArgumentError("sigma_inflow must provide the components xx, yy and xy."))
        sigma = (xx = sigma_inflow.xx, yy = sigma_inflow.yy, xy = sigma_inflow.xy)
        for (name, data) in (
            ("pressure", pressure),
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
        return new{typeof(pressure),typeof(phi_inflow),typeof(sigma),typeof(resource_inflow)}(
            parsed, pressure, phi_inflow, sigma, resource_inflow,
        )
    end
end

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
`y = Ly`, whose boundary consists of walls and of openings. A cavity may have
openings in any side (a channel driven by the pressure difference between
openings in the sides `x = 0` and `x = Lx`, for example); a periodic channel
only in its bottom and top sides.

- `bottom_opening`, `top_opening`, `left_opening`, `right_opening`: a
  [`BoundaryOpening`](@ref) or `nothing`. At least one opening is required; a
  domain without openings is a `ClosedDomainBoundaryData` domain. The faces of an opening are pressure
  faces: the normal velocity is free, the tangential velocity vanishes, and
  the pressure datum and the inflow data of the opening apply.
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

Growth is admitted: with an opening the constraint `D u = G` is solvable for
every growth field, the net outflow through the openings equals the integral
of `G` at every stage, and the pressure needs no gauge. Inflow through part of
an opening is admitted and carries the inflow data of the opening.

Sampling. Each evaluation samples every datum once, at its own time: the wall
velocities enter the affine viscous load, the convection and the velocity
gradient (see `ClosedDomainBoundaryData`); the opening data enter the donors
of the transport (indicator, log tensor and resource) and the traction load
of the pressure faces. The predictor evaluation uses the data at `t^n` and the
provisional evaluation those at `t^{n+1}`.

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
            (opening === nothing || opening isa BoundaryOpening) || throw(ArgumentError(
                "$name must be a BoundaryOpening or nothing."
            ))
        end
        all(o -> o[2] === nothing, openings) && throw(ArgumentError(
            "PartiallyOpenBoundaryData needs at least one opening; a domain bounded by walls only is a " *
            "ClosedDomainBoundaryData domain."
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
Faces of a side (indices along the side, increasing) inside the intervals of
`opening`. Every interval endpoint must coincide with a grid line `lines[k]`
up to `64 eps` times the length of the side.
"""
function _opening_faces(opening::BoundaryOpening, lines::Vector{Float64}, side::AbstractString)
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
`correction` entry. A `nothing` datum marks a value owned by `boundary`: the
scheme samples it, face by face, at every evaluation, and any other code path
that tries to evaluate it raises an error instead of using a stale value. A
periodic direction is `Periodic()` for every field.
"""
function partially_open_boundary_conditions(boundary::PartiallyOpenBoundaryData, metrics::MeshMetrics)
    wall_normal = Dirichlet(0.0)
    tangential = Dirichlet(nothing)
    zero_flux = Neumann(0.0)
    open = AdvectiveOutflow(nothing)
    opened = (bottom = boundary.bottom_opening !== nothing, top = boundary.top_opening !== nothing,
              left = boundary.left_opening !== nothing, right = boundary.right_opening !== nothing)
    normal(side) = getfield(opened, side) ? open : wall_normal
    scalar(side) = getfield(opened, side) ? open : zero_flux
    correction(side) = getfield(opened, side) ? Dirichlet(nothing) : zero_flux
    resource(side, bc) = getfield(opened, side) ? open : bc isa Dirichlet ? Dirichlet(nothing) : zero_flux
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
        "cavity [0, Lx] x [0, Ly] bounded by walls with openings in any side, and a channel periodic in x " *
        "with openings in the sides y = 0 and y = Ly, on a uniform grid of square cells (Lx/Nx = Ly/Ny) " *
        "with Nx, Ny >= 3; other configurations are not verified."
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
Static data must fit the grid: the openings consist of whole faces of their
side, vector data of an opening have one value per face of the opening, wall
velocities and Dirichlet data as in a closed domain, and a static wall
velocity of a side with an opening vanishes at the vertices of the opening.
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
        for (name, data) in (
            ("pressure", opening.pressure), ("phi_inflow", opening.phi_inflow),
            ("sigma_inflow.xx", opening.sigma_inflow.xx), ("sigma_inflow.yy", opening.sigma_inflow.yy),
            ("sigma_inflow.xy", opening.sigma_inflow.xy), ("resource_inflow", opening.resource_inflow),
        )
            (data isa AbstractVector && length(data) != n_open) && throw(DimensionMismatch(
                "$(side)_opening.$name must have one value per face of the opening ($n_open)."
            ))
        end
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
        faces = findall(==(:pressure), getproperty(ops.geometry, side))
        along = side in (:bottom, :top)
        x = (along ? x_centres : y_centres)[faces]
        n_side = along ? Nx : Ny
        name = "$(side)_opening"
        pressure = _evaluate_opening_datum(opening.pressure, x, t, "$name.pressure")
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
    return (bottom = sides.bottom, top = sides.top, left = sides.left, right = sides.right, pressure = pressure,
            resource_inflow = NamedTuple(inflow))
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
    for j in axes(ops.xprescribed, 2), i in axes(ops.xprescribed, 1)
        (ops.xprescribed[i, j] > 0 && !iszero(state.U[i, j])) && throw(ArgumentError(
            "$_PC_NAME: the normal velocity of the wall face state.U[$i, $j] must vanish."
        ))
    end
    for j in axes(ops.yprescribed, 2), i in axes(ops.yprescribed, 1)
        (ops.yprescribed[i, j] > 0 && !iszero(state.V[i, j])) && throw(ArgumentError(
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

raw"""
    ClassifiedBoundaryOperators

Constraint, mass and viscous operators of a staggered MAC discretization of a
rectangle whose boundary faces are classified one by one. Each direction is
either periodic or bounded, and every face of a bounded side belongs to one of
three classes:

- `:wall`: impermeable; the normal velocity is zero and the tangential
  velocity is prescribed (zero for a fixed wall, nonzero for a moving wall);
- `:inlet`: the normal velocity `b` and the tangential velocity are
  prescribed;
- `:pressure`: open; the normal velocity is free, the tangential velocity is
  zero and a pressure datum is prescribed.

Walls and inlets are the prescribed-velocity faces. Classes may change along
a side (an aperture in a wall); the tangential velocity of a side must vanish
at every vertex of its pressure faces.

Unknowns and layout. The free velocity vector `u` contains the normal
velocities of the interior faces and of the pressure faces: first the
x-faces `U[i, j]` (`i` fastest, then `j`), then the y-faces `V[i, j]`; the
prescribed normal velocities form the vector `b` in the same order. In a
periodic direction the duplicated face (`U[Nx + 1, :]` or `V[:, Ny + 1]`) is
identified with the first one. Cell arrays are ordered with `i` fastest; the
vertices `(i, j)`, at `(x_{i-1/2}, y_{j-1/2})`, are ordered with `i` fastest
and include the vertices of the bounded sides. The tangential traces `tau`
are the tangential velocities at the vertices of the bounded sides, in the
order bottom, top (`u` at the vertices `i`), left, right (`v` at the vertices
`j`); see [`classified_tangential_traces`](@ref).

Operators. With the cell volumes `W` and the velocity masses `M` (the dual
volume of a face; half of it on a pressure face, between the face and the
centre of its cell),

- the realized divergence is `D u + D_P b`;
- `H` is the homogeneous pressure gradient on the free faces: the centre
  difference across an interior face and, on a pressure face, the difference
  between a zero boundary value and the adjacent centre over the half
  distance. Then `M H = -D' W` exactly;
- if at least one pressure face exists, `D` has full row rank and `D H` is
  invertible. Otherwise `H` vanishes exactly on the constants, the range of
  `D` is the `W`-orthogonal complement of the constants, and a pressure gauge
  is needed (see [`solve_classified_saddle`](@ref));
- the strain rates are affine: `X u + X_P b`, `Y u + Y_P b` at the cell
  centres and `S u + S_P b + S_T tau` at the vertices, where a difference
  towards a bounded side uses the tangential trace at half distance; the
  viscous acceleration is `L(nu) u + l(nu, b, tau)` with

  M (L u + l) = -( X' N (X u + X_P b) + Y' N (Y u + Y_P b)
                   + S' Q (S u + S_P b + S_T tau) ),

  `N = diag(2 W nu)`, `Q = diag(w nu_q)`, the vertex control areas `w`
  (halved on a bounded side, quartered at a corner of the domain) and the
  arithmetic mean `nu_q` of the cell viscosities adjacent to each vertex.
  `M L` is symmetric negative semidefinite, and the affine part `l` carries
  every prescribed velocity.

The open-boundary data enter through [`classified_traction_load`](@ref) and
the half-cell rows of [`classified_open_face_acceleration`](@ref), the
resource transport through [`assemble_classified_resource_operator`](@ref).

On an x-periodic channel with a wall at the bottom and pressure faces at the
top, every operator coincides with the corresponding operator of
`OpenChannelOperators` and of `ResourceTransport.assemble_resource_mass_operator`,
assembled in the same order of floating-point operations. Assembly is generic
in the number type, so that the exact identities can be checked in rational
arithmetic. A configuration may use these operators only once its boundary
treatment has been verified: `StructurePreservingPredictorCorrector` uses them
for closed domains (`ClosedDomainBoundaryData`), bounded by walls with
prescribed tangential velocities, where the pressure carries the gauge of
[`solve_classified_saddle`](@ref) and [`solve_classified_pressure`](@ref).
"""
module ClassifiedBoundaryOperators

using LinearAlgebra
using SparseArrays
using ..MeshGeneration

export ClassifiedMACGeometry,
       ClassifiedMACOperators,
       build_classified_operators,
       classified_velocity_vector,
       classified_prescribed_velocity,
       classified_velocity_arrays!,
       classified_tangential_traces,
       classified_strain_rates,
       classified_corner_viscosity,
       build_classified_viscous_operator,
       classified_viscous_affine_load,
       classified_boundary_extrapolation,
       classified_traction_load,
       classified_open_face_acceleration,
       build_classified_saddle_matrix,
       build_classified_gauged_saddle_matrix,
       classified_divergence_compatibility,
       solve_classified_saddle,
       solve_classified_pressure,
       SparseFactorizationCache,
       factorization_cache_statistics,
       empty_factorization_cache!,
       release_factorization!,
       cached_sparse_solve,
       ViscousOperatorMemo,
       memoized_viscous_operator,
       classified_boundary_velocity_flux,
       assemble_classified_resource_operator,
       classified_resource_boundary_transfers

const FACE_CLASSES = (:wall, :inlet, :pressure)
const SIDES = (:left, :right, :bottom, :top)

# ==============================================================================
# GEOMETRY
# ==============================================================================

"""
    ClassifiedMACGeometry(metrics; left, right, bottom, top)
    ClassifiedMACGeometry(Nx, Ny, dx_c, dy_c, dx_f, dy_f; periodic_x, periodic_y,
                          left, right, bottom, top, centre_weights=nothing)

Spacings and face classes of a rectangle, with the spacing conventions of
`MeshMetrics`: `dx_c`, `dy_c` are the cell widths and heights; `dx_f[i]` is
the distance between the centres of the cells `i - 1` and `i`, wrapped in a
periodic direction and, on a bounded side, twice the distance between the
side and the adjacent centre (likewise `dy_f`).

The classes of a bounded side are given as one symbol for the whole side or
as a vector with one symbol per face (`Ny` for `left` and `right`, `Nx` for
`bottom` and `top`); `nothing` (the default) is a fixed wall. A periodic side
takes no classes. A bounded direction needs at least two cells.

`centre_weights` are the weights of the face values in the cell-centre value
of the normal velocity, `(wx_minus, wx_plus, wy_minus, wy_plus)`; they are
read from the metrics, and default to `1/2` otherwise.
"""
struct ClassifiedMACGeometry{T<:Real}
    Nx::Int
    Ny::Int
    dx_c::Vector{T}
    dy_c::Vector{T}
    dx_f::Vector{T}
    dy_f::Vector{T}
    periodic_x::Bool
    periodic_y::Bool
    left::Vector{Symbol}
    right::Vector{Symbol}
    bottom::Vector{Symbol}
    top::Vector{Symbol}
    wx_minus::Vector{T}
    wx_plus::Vector{T}
    wy_minus::Vector{T}
    wy_plus::Vector{T}

    function ClassifiedMACGeometry(
        Nx::Integer,
        Ny::Integer,
        dx_c::AbstractVector{T},
        dy_c::AbstractVector{T},
        dx_f::AbstractVector{T},
        dy_f::AbstractVector{T};
        periodic_x::Bool,
        periodic_y::Bool,
        left = nothing,
        right = nothing,
        bottom = nothing,
        top = nothing,
        centre_weights = nothing,
    ) where {T<:Real}
        Nx >= (periodic_x ? 1 : 2) || throw(ArgumentError(
            "A bounded x-direction needs at least two cells and a periodic one at least one."
        ))
        Ny >= (periodic_y ? 1 : 2) || throw(ArgumentError(
            "A bounded y-direction needs at least two cells and a periodic one at least one."
        ))
        length(dx_c) == Nx || throw(DimensionMismatch("dx_c must have length Nx = $Nx."))
        length(dy_c) == Ny || throw(DimensionMismatch("dy_c must have length Ny = $Ny."))
        length(dx_f) == Nx + 1 || throw(DimensionMismatch("dx_f must have length Nx + 1 = $(Nx + 1)."))
        length(dy_f) == Ny + 1 || throw(DimensionMismatch("dy_f must have length Ny + 1 = $(Ny + 1)."))
        for (name, v) in (("dx_c", dx_c), ("dy_c", dy_c), ("dx_f", dx_f), ("dy_f", dy_f))
            all(x -> isfinite(x) && x > 0, v) || throw(ArgumentError(
                "$name must contain finite, strictly positive spacings."
            ))
        end
        (!periodic_x || dx_f[1] == dx_f[Nx + 1]) || throw(ArgumentError(
            "In the periodic x-direction dx_f[1] and dx_f[Nx + 1] are the same wrapped distance."
        ))
        (!periodic_y || dy_f[1] == dy_f[Ny + 1]) || throw(ArgumentError(
            "In the periodic y-direction dy_f[1] and dy_f[Ny + 1] are the same wrapped distance."
        ))
        left_c = _side_classes(left, Ny, periodic_x, "left")
        right_c = _side_classes(right, Ny, periodic_x, "right")
        bottom_c = _side_classes(bottom, Nx, periodic_y, "bottom")
        top_c = _side_classes(top, Nx, periodic_y, "top")
        if centre_weights === nothing
            half = one(T) / 2
            weights = (fill(half, Nx), fill(half, Nx), fill(half, Ny), fill(half, Ny))
        else
            weights = (collect(T, centre_weights.wx_minus), collect(T, centre_weights.wx_plus),
                       collect(T, centre_weights.wy_minus), collect(T, centre_weights.wy_plus))
            (length(weights[1]) == length(weights[2]) == Nx &&
             length(weights[3]) == length(weights[4]) == Ny) || throw(DimensionMismatch(
                "The centre weights must have Nx values in x and Ny values in y."
            ))
        end
        return new{T}(Int(Nx), Int(Ny), collect(dx_c), collect(dy_c), collect(dx_f), collect(dy_f),
                      periodic_x, periodic_y, left_c, right_c, bottom_c, top_c, weights...)
    end
end

function ClassifiedMACGeometry(
    metrics::MeshMetrics;
    left = nothing,
    right = nothing,
    bottom = nothing,
    top = nothing,
)
    return ClassifiedMACGeometry(
        metrics.Nx,
        metrics.Ny,
        Float64.(metrics.dx_c),
        Float64.(metrics.dy_c),
        Float64.(metrics.dx_f),
        Float64.(metrics.dy_f);
        periodic_x = metrics.periodic_x,
        periodic_y = metrics.periodic_y,
        left = left,
        right = right,
        bottom = bottom,
        top = top,
        centre_weights = (
            wx_minus = Float64.(metrics.wL_f2cx),
            wx_plus = Float64.(metrics.wR_f2cx),
            wy_minus = Float64.(metrics.wB_f2cy),
            wy_plus = Float64.(metrics.wT_f2cy),
        ),
    )
end

function _side_classes(value, n::Int, periodic::Bool, name::AbstractString)
    if periodic
        value === nothing || throw(ArgumentError("The $name side is periodic and takes no face classes."))
        return Symbol[]
    end
    classes = value === nothing ? fill(:wall, n) :
              value isa Symbol ? fill(value, n) : collect(Symbol, value)
    length(classes) == n || throw(DimensionMismatch("The $name side has $n faces; received $(length(classes)) classes."))
    all(in(FACE_CLASSES), classes) || throw(ArgumentError(
        "Face classes must be :wall, :inlet or :pressure; received $(unique(classes)) on the $name side."
    ))
    return classes
end

@inline _cell(i, j, Nx) = i + (j - 1) * Nx
@inline _wrap(i, N) = mod1(i, N)

_is_boundary_xface(g::ClassifiedMACGeometry, i::Int) = !g.periodic_x && (i == 1 || i == g.Nx + 1)
_is_boundary_yface(g::ClassifiedMACGeometry, j::Int) = !g.periodic_y && (j == 1 || j == g.Ny + 1)
_xface_class(g::ClassifiedMACGeometry, i::Int, j::Int) = i == 1 ? g.left[j] : g.right[j]
_yface_class(g::ClassifiedMACGeometry, i::Int, j::Int) = j == 1 ? g.bottom[i] : g.top[i]

# ==============================================================================
# OPERATORS
# ==============================================================================

mutable struct _Triplets{T}
    I::Vector{Int}
    J::Vector{Int}
    V::Vector{T}
end
_Triplets{T}() where {T} = _Triplets{T}(Int[], Int[], T[])
_push!(t::_Triplets, i, j, v) = (push!(t.I, i); push!(t.J, j); push!(t.V, v); nothing)
_matrix(t::_Triplets{T}, m, n) where {T} = sparse(t.I, t.J, t.V, m, n)

"""
Static operators of a classified rectangle; see the module documentation.

Fields: `geometry`; the face layout `xfree`, `yfree` (free index of every
face of the full MAC arrays, zero for prescribed faces) and `xprescribed`,
`yprescribed`; `nfree`, `nprescribed`; `D` and `D_prescribed`; `H`;
`velocity_mass` (diagonal of `M`), `cell_volume` (diagonal of `W`); the
strain-rate maps `X`, `Y` (cells x free faces), `S` (vertices x free faces)
and their affine parts `X_prescribed`, `Y_prescribed`, `S_prescribed`
(columns: prescribed faces) and `S_tangential` (columns: tangential traces);
`corner_weight`; the vertex counts `nvx`, `nvy`; the trace layout
`trace_ranges`; and, for the pressure faces in the order of the free
unknowns, `pressure_faces` (free index), `pressure_side`, `pressure_cell`
(adjacent cell), `pressure_inner_cell` (next cell inwards), `pressure_sign`
(`+1` if the outward normal is `+x` or `+y`), `pressure_half` (distance to the
adjacent centre) and `pressure_ratio` (that distance over the distance between
the two centres).
"""
struct ClassifiedMACOperators{T<:Real}
    geometry::ClassifiedMACGeometry{T}
    xfree::Matrix{Int}
    yfree::Matrix{Int}
    xprescribed::Matrix{Int}
    yprescribed::Matrix{Int}
    nfree::Int
    nprescribed::Int
    D::SparseMatrixCSC{T,Int}
    D_prescribed::SparseMatrixCSC{T,Int}
    H::SparseMatrixCSC{T,Int}
    velocity_mass::Vector{T}
    cell_volume::Vector{T}
    X::SparseMatrixCSC{T,Int}
    Y::SparseMatrixCSC{T,Int}
    S::SparseMatrixCSC{T,Int}
    X_prescribed::SparseMatrixCSC{T,Int}
    Y_prescribed::SparseMatrixCSC{T,Int}
    S_prescribed::SparseMatrixCSC{T,Int}
    S_tangential::SparseMatrixCSC{T,Int}
    corner_weight::Vector{T}
    nvx::Int
    nvy::Int
    trace_ranges::NamedTuple{(:bottom, :top, :left, :right),NTuple{4,UnitRange{Int}}}
    pressure_faces::Vector{Int}
    pressure_side::Vector{Symbol}
    pressure_cell::Vector{Int}
    pressure_inner_cell::Vector{Int}
    pressure_sign::Vector{Int}
    pressure_half::Vector{T}
    pressure_ratio::Vector{T}
end

"""Number of tangential traces of a classified rectangle."""
_trace_count(ops::ClassifiedMACOperators) = last(ops.trace_ranges.right)

"""Whether at least one face is a pressure face."""
_is_open(ops::ClassifiedMACOperators) = !isempty(ops.pressure_faces)

function _face_layout(g::ClassifiedMACGeometry)
    Nx, Ny = g.Nx, g.Ny
    xfree = zeros(Int, Nx + 1, Ny)
    yfree = zeros(Int, Nx, Ny + 1)
    xprescribed = zeros(Int, Nx + 1, Ny)
    yprescribed = zeros(Int, Nx, Ny + 1)
    nf = 0
    np = 0
    for j in 1:Ny, i in 1:(g.periodic_x ? Nx : Nx + 1)
        if _is_boundary_xface(g, i) && _xface_class(g, i, j) !== :pressure
            np += 1
            xprescribed[i, j] = np
        else
            nf += 1
            xfree[i, j] = nf
        end
    end
    g.periodic_x && (xfree[Nx + 1, :] .= xfree[1, :])
    for j in 1:(g.periodic_y ? Ny : Ny + 1), i in 1:Nx
        if _is_boundary_yface(g, j) && _yface_class(g, i, j) !== :pressure
            np += 1
            yprescribed[i, j] = np
        else
            nf += 1
            yfree[i, j] = nf
        end
    end
    g.periodic_y && (yfree[:, Ny + 1] .= yfree[:, 1])
    return xfree, yfree, xprescribed, yprescribed, nf, np
end

"""
    build_classified_operators(geometry) -> ClassifiedMACOperators

Assemble the layout, `D`, `D_P`, `H`, `M`, `W`, the strain-rate maps and their
affine parts, the vertex control areas and the pressure-face data.
"""
function build_classified_operators(g::ClassifiedMACGeometry{T}) where {T}
    Nx, Ny = g.Nx, g.Ny
    nc = Nx * Ny
    xfree, yfree, xpres, ypres, nf, np = _face_layout(g)
    one_T = one(T)

    function push_x!(F, P, row, i, j, value)
        k = xfree[i, j]
        k > 0 ? _push!(F, row, k, value) : _push!(P, row, xpres[i, j], value)
    end
    function push_y!(F, P, row, i, j, value)
        k = yfree[i, j]
        k > 0 ? _push!(F, row, k, value) : _push!(P, row, ypres[i, j], value)
    end

    # Normal strain rates at the cell centres: the right face before the left
    # face and the top face before the bottom face.
    XF, XP, YF, YP = _Triplets{T}(), _Triplets{T}(), _Triplets{T}(), _Triplets{T}()
    for j in 1:Ny, i in 1:Nx
        row = _cell(i, j, Nx)
        push_x!(XF, XP, row, i + 1, j, one_T / g.dx_c[i])
        push_x!(XF, XP, row, i, j, -one_T / g.dx_c[i])
        push_y!(YF, YP, row, i, j + 1, one_T / g.dy_c[j])
        push_y!(YF, YP, row, i, j, -one_T / g.dy_c[j])
    end
    X = _matrix(XF, nc, nf)
    Y = _matrix(YF, nc, nf)
    X_prescribed = _matrix(XP, nc, np)
    Y_prescribed = _matrix(YP, nc, np)
    D = X + Y
    D_prescribed = X_prescribed + Y_prescribed

    # Homogeneous pressure gradient on the free faces: the left x-face and the
    # top y-face of every cell, then the right and bottom boundary faces.
    HT = _Triplets{T}()
    for j in 1:Ny, i in 1:Nx
        row = xfree[i, j]
        if row > 0
            if g.periodic_x || i > 1
                im = g.periodic_x ? _wrap(i - 1, Nx) : i - 1
                _push!(HT, row, _cell(i, j, Nx), one_T / g.dx_f[i])
                _push!(HT, row, _cell(im, j, Nx), -one_T / g.dx_f[i])
            else
                _push!(HT, row, _cell(1, j, Nx), one_T / (g.dx_f[1] / 2))
            end
        end
        row = yfree[i, j + 1]
        if row > 0
            if g.periodic_y || j < Ny
                jp = g.periodic_y ? _wrap(j + 1, Ny) : j + 1
                _push!(HT, row, _cell(i, jp, Nx), one_T / g.dy_f[j + 1])
                _push!(HT, row, _cell(i, j, Nx), -one_T / g.dy_f[j + 1])
            else
                _push!(HT, row, _cell(i, Ny, Nx), -one_T / (g.dy_f[Ny + 1] / 2))
            end
        end
    end
    if !g.periodic_x
        for j in 1:Ny
            row = xfree[Nx + 1, j]
            row > 0 && _push!(HT, row, _cell(Nx, j, Nx), -one_T / (g.dx_f[Nx + 1] / 2))
        end
    end
    if !g.periodic_y
        for i in 1:Nx
            row = yfree[i, 1]
            row > 0 && _push!(HT, row, _cell(i, 1, Nx), one_T / (g.dy_f[1] / 2))
        end
    end
    H = _matrix(HT, nf, nc)

    # Control volumes.
    cell_volume = zeros(T, nc)
    for j in 1:Ny, i in 1:Nx
        cell_volume[_cell(i, j, Nx)] = g.dx_c[i] * g.dy_c[j]
    end
    velocity_mass = zeros(T, nf)
    for j in 1:Ny, i in 1:(g.periodic_x ? Nx : Nx + 1)
        k = xfree[i, j]
        k > 0 || continue
        velocity_mass[k] = (_is_boundary_xface(g, i) ? g.dx_f[i] / 2 : g.dx_f[i]) * g.dy_c[j]
    end
    for j in 1:(g.periodic_y ? Ny : Ny + 1), i in 1:Nx
        k = yfree[i, j]
        k > 0 || continue
        velocity_mass[k] = g.dx_c[i] * (_is_boundary_yface(g, j) ? g.dy_f[j] / 2 : g.dy_f[j])
    end

    # Tangential traces: bottom and top (u at the vertices i), then left and
    # right (v at the vertices j).
    nvx = g.periodic_x ? Nx : Nx + 1
    nvy = g.periodic_y ? Ny : Ny + 1
    ny_side = g.periodic_y ? 0 : nvx
    nx_side = g.periodic_x ? 0 : nvy
    trace_ranges = (
        bottom = 1:ny_side,
        top = (ny_side + 1):(2 * ny_side),
        left = (2 * ny_side + 1):(2 * ny_side + nx_side),
        right = (2 * ny_side + nx_side + 1):(2 * ny_side + 2 * nx_side),
    )
    ntrace = 2 * ny_side + 2 * nx_side

    # Shear rates S = du/dy + dv/dx at the vertices; a difference towards a
    # bounded side uses the tangential trace at half distance.
    SF, SP, ST = _Triplets{T}(), _Triplets{T}(), _Triplets{T}()
    corner_weight = zeros(T, nvx * nvy)
    for jv in 1:nvy, i in 1:nvx
        row = i + (jv - 1) * nvx
        if !g.periodic_y && jv == 1
            d = g.dy_f[1] / 2
            push_x!(SF, SP, row, i, 1, one_T / d)
            _push!(ST, row, trace_ranges.bottom[i], -one_T / d)
            wy = d
        elseif !g.periodic_y && jv == Ny + 1
            d = g.dy_f[Ny + 1] / 2
            push_x!(SF, SP, row, i, Ny, -one_T / d)
            _push!(ST, row, trace_ranges.top[i], one_T / d)
            wy = d
        else
            jb = g.periodic_y ? _wrap(jv - 1, Ny) : jv - 1
            push_x!(SF, SP, row, i, jv, one_T / g.dy_f[jv])
            push_x!(SF, SP, row, i, jb, -one_T / g.dy_f[jv])
            wy = g.dy_f[jv]
        end
        if !g.periodic_x && i == 1
            d = g.dx_f[1] / 2
            push_y!(SF, SP, row, 1, jv, one_T / d)
            _push!(ST, row, trace_ranges.left[jv], -one_T / d)
            wx = d
        elseif !g.periodic_x && i == Nx + 1
            d = g.dx_f[Nx + 1] / 2
            push_y!(SF, SP, row, Nx, jv, -one_T / d)
            _push!(ST, row, trace_ranges.right[jv], one_T / d)
            wx = d
        else
            im = g.periodic_x ? _wrap(i - 1, Nx) : i - 1
            push_y!(SF, SP, row, i, jv, one_T / g.dx_f[i])
            push_y!(SF, SP, row, im, jv, -one_T / g.dx_f[i])
            wx = g.dx_f[i]
        end
        corner_weight[row] = wx * wy
    end
    S = _matrix(SF, nvx * nvy, nf)
    S_prescribed = _matrix(SP, nvx * nvy, np)
    S_tangential = _matrix(ST, nvx * nvy, ntrace)

    # Pressure faces in the order of the free unknowns.
    pressure = Tuple{Int,Symbol,Int,Int,Int,T,T}[]
    if !g.periodic_x
        for j in 1:Ny
            k = xfree[1, j]
            k > 0 && push!(pressure, (k, :left, _cell(1, j, Nx), _cell(2, j, Nx), -1,
                                      g.dx_f[1] / 2, (g.dx_f[1] / 2) / g.dx_f[2]))
            k = xfree[Nx + 1, j]
            k > 0 && push!(pressure, (k, :right, _cell(Nx, j, Nx), _cell(Nx - 1, j, Nx), 1,
                                      g.dx_f[Nx + 1] / 2, (g.dx_f[Nx + 1] / 2) / g.dx_f[Nx]))
        end
    end
    if !g.periodic_y
        for i in 1:Nx
            k = yfree[i, 1]
            k > 0 && push!(pressure, (k, :bottom, _cell(i, 1, Nx), _cell(i, 2, Nx), -1,
                                      g.dy_f[1] / 2, (g.dy_f[1] / 2) / g.dy_f[2]))
            k = yfree[i, Ny + 1]
            k > 0 && push!(pressure, (k, :top, _cell(i, Ny, Nx), _cell(i, Ny - 1, Nx), 1,
                                      g.dy_f[Ny + 1] / 2, (g.dy_f[Ny + 1] / 2) / g.dy_f[Ny]))
        end
    end
    sort!(pressure; by = first)

    return ClassifiedMACOperators{T}(
        g, xfree, yfree, xpres, ypres, nf, np,
        D, D_prescribed, H, velocity_mass, cell_volume,
        X, Y, S, X_prescribed, Y_prescribed, S_prescribed, S_tangential,
        corner_weight, nvx, nvy, trace_ranges,
        [p[1] for p in pressure], [p[2] for p in pressure], [p[3] for p in pressure],
        [p[4] for p in pressure], [p[5] for p in pressure], T[p[6] for p in pressure],
        T[p[7] for p in pressure],
    )
end

# ==============================================================================
# VELOCITY VECTORS AND BOUNDARY DATA
# ==============================================================================

function _check_arrays(ops::ClassifiedMACOperators, U, V)
    g = ops.geometry
    size(U) == (g.Nx + 1, g.Ny) || throw(DimensionMismatch("U must have size $((g.Nx + 1, g.Ny))."))
    size(V) == (g.Nx, g.Ny + 1) || throw(DimensionMismatch("V must have size $((g.Nx, g.Ny + 1))."))
    return nothing
end

"""
    classified_velocity_vector(ops, U, V) -> u

Gather the free velocities from full MAC arrays `U` (`(Nx + 1) x Ny`) and
`V` (`Nx x (Ny + 1)`).
"""
function classified_velocity_vector(ops::ClassifiedMACOperators, U, V)
    _check_arrays(ops, U, V)
    u = zeros(promote_type(eltype(U), eltype(V)), ops.nfree)
    for j in axes(ops.xfree, 2), i in axes(ops.xfree, 1)
        k = ops.xfree[i, j]
        k > 0 && (u[k] = U[i, j])
    end
    for j in axes(ops.yfree, 2), i in axes(ops.yfree, 1)
        k = ops.yfree[i, j]
        k > 0 && (u[k] = V[i, j])
    end
    return u
end

"""
    classified_prescribed_velocity(ops, U, V) -> b

Gather the normal velocities of the prescribed faces (walls and inlets) from
full MAC arrays.
"""
function classified_prescribed_velocity(ops::ClassifiedMACOperators, U, V)
    _check_arrays(ops, U, V)
    b = zeros(promote_type(eltype(U), eltype(V)), ops.nprescribed)
    for j in axes(ops.xprescribed, 2), i in axes(ops.xprescribed, 1)
        k = ops.xprescribed[i, j]
        k > 0 && (b[k] = U[i, j])
    end
    for j in axes(ops.yprescribed, 2), i in axes(ops.yprescribed, 1)
        k = ops.yprescribed[i, j]
        k > 0 && (b[k] = V[i, j])
    end
    return b
end

"""
    classified_velocity_arrays!(U, V, ops, u, b=zeros) -> (U, V)

Scatter the free velocities `u` and the prescribed normal velocities `b` into
full MAC arrays, writing the duplicated face of each periodic direction.
"""
function classified_velocity_arrays!(U, V, ops::ClassifiedMACOperators, u::AbstractVector,
                                     b::AbstractVector = zeros(eltype(u), ops.nprescribed))
    _check_arrays(ops, U, V)
    length(u) == ops.nfree || throw(DimensionMismatch("u must have length $(ops.nfree)."))
    length(b) == ops.nprescribed || throw(DimensionMismatch("b must have length $(ops.nprescribed)."))
    for j in axes(U, 2), i in axes(U, 1)
        k = ops.xfree[i, j]
        U[i, j] = k > 0 ? u[k] : b[ops.xprescribed[i, j]]
    end
    for j in axes(V, 2), i in axes(V, 1)
        k = ops.yfree[i, j]
        V[i, j] = k > 0 ? u[k] : b[ops.yprescribed[i, j]]
    end
    return U, V
end

"""Prescribed normal velocities must vanish on the walls."""
function _check_prescribed(ops::ClassifiedMACOperators, b::AbstractVector)
    g = ops.geometry
    length(b) == ops.nprescribed || throw(DimensionMismatch("b must have length $(ops.nprescribed)."))
    all(isfinite, b) || throw(ArgumentError("The prescribed normal velocities must be finite."))
    for j in axes(ops.xprescribed, 2), i in axes(ops.xprescribed, 1)
        k = ops.xprescribed[i, j]
        (k > 0 && _xface_class(g, i, j) === :wall && !iszero(b[k])) && throw(ArgumentError(
            "The normal velocity of the wall face U[$i, $j] must vanish."
        ))
    end
    for j in axes(ops.yprescribed, 2), i in axes(ops.yprescribed, 1)
        k = ops.yprescribed[i, j]
        (k > 0 && _yface_class(g, i, j) === :wall && !iszero(b[k])) && throw(ArgumentError(
            "The normal velocity of the wall face V[$i, $j] must vanish."
        ))
    end
    return nothing
end

# Faces of a bounded side adjacent to its vertex k (periodic wrap along the side).
function _side_faces_at_vertex(n::Int, periodic::Bool, k::Int)
    faces = Int[]
    if periodic
        push!(faces, _wrap(k - 1, n), _wrap(k, n))
    else
        k > 1 && push!(faces, k - 1)
        k <= n && push!(faces, k)
    end
    return faces
end

"""Tangential traces must vanish at the vertices of pressure faces."""
function _check_traces(ops::ClassifiedMACOperators, tau::AbstractVector)
    g = ops.geometry
    length(tau) == _trace_count(ops) || throw(DimensionMismatch("tau must have length $(_trace_count(ops))."))
    all(isfinite, tau) || throw(ArgumentError("The tangential traces must be finite."))
    for (side, classes, n, periodic) in ((:bottom, g.bottom, g.Nx, g.periodic_x), (:top, g.top, g.Nx, g.periodic_x),
                                         (:left, g.left, g.Ny, g.periodic_y), (:right, g.right, g.Ny, g.periodic_y))
        range = getfield(ops.trace_ranges, side)
        for (k, index) in enumerate(range)
            iszero(tau[index]) && continue
            any(classes[f] === :pressure for f in _side_faces_at_vertex(n, periodic, k)) && throw(ArgumentError(
                "The tangential velocity of the $side side must vanish at its vertex $k, " *
                "which bounds a pressure face."
            ))
        end
    end
    return nothing
end

"""
    classified_tangential_traces(ops; bottom=0, top=0, left=0, right=0) -> tau

Tangential traces of the bounded sides, in the layout of `S_tangential`: the
velocity `u` at the vertices `x_{i-1/2}` of the bottom and top sides and the
velocity `v` at the vertices `y_{j-1/2}` of the left and right sides. Each
side takes a number or one value per vertex (`Nx + 1` along a bounded
x-direction, `Nx` along a periodic one; likewise in y). The traces of a
moving wall are its tangential velocity; they must vanish at every vertex of
a pressure face, where the tangential velocity is zero.
"""
function classified_tangential_traces(ops::ClassifiedMACOperators{T}; bottom = 0, top = 0, left = 0, right = 0) where {T}
    tau = zeros(T, _trace_count(ops))
    for (side, value) in ((:bottom, bottom), (:top, top), (:left, left), (:right, right))
        range = getfield(ops.trace_ranges, side)
        if isempty(range)
            (value isa Number && iszero(value)) || throw(ArgumentError(
                "The $side side is periodic and has no tangential trace."
            ))
            continue
        end
        if value isa Number
            tau[range] .= value
        else
            length(value) == length(range) || throw(DimensionMismatch(
                "The $side traces need $(length(range)) vertex values."
            ))
            tau[range] .= value
        end
    end
    _check_traces(ops, tau)
    return tau
end

"""
    classified_strain_rates(ops, u, b, tau) -> (X, Y, S)

Normal strain rates at the cell centres and shear rates at the vertices of
the velocity with free part `u`, prescribed normal velocities `b` and
tangential traces `tau`.
"""
function classified_strain_rates(ops::ClassifiedMACOperators, u::AbstractVector, b::AbstractVector, tau::AbstractVector)
    return (ops.X * u .+ ops.X_prescribed * b,
            ops.Y * u .+ ops.Y_prescribed * b,
            ops.S * u .+ ops.S_prescribed * b .+ ops.S_tangential * tau)
end

# ==============================================================================
# VISCOUS OPERATOR
# ==============================================================================

"""
    classified_corner_viscosity(ops, nu) -> nu_q

Arithmetic mean of the cell viscosities adjacent to each vertex: four cells
in the interior, two on a bounded side and one at a corner of the domain.
"""
function classified_corner_viscosity(ops::ClassifiedMACOperators, nu::AbstractArray)
    g = ops.geometry
    Nx, Ny = g.Nx, g.Ny
    length(nu) == Nx * Ny || throw(DimensionMismatch("nu must have $(Nx * Ny) cell values."))
    nuv = vec(nu)
    T = eltype(nuv)
    out = zeros(T, ops.nvx * ops.nvy)
    for jv in 1:ops.nvy, i in 1:ops.nvx
        rows = (!g.periodic_y && jv == 1) ? (1,) :
               (!g.periodic_y && jv == Ny + 1) ? (Ny,) :
               (g.periodic_y ? _wrap(jv - 1, Ny) : jv - 1, jv)
        s = zero(T)
        if !g.periodic_x && (i == 1 || i == Nx + 1)
            column = i == 1 ? 1 : Nx
            for jj in rows
                s += nuv[_cell(column, jj, Nx)]
            end
            out[i + (jv - 1) * ops.nvx] = s / length(rows)
        else
            im = g.periodic_x ? _wrap(i - 1, Nx) : i - 1
            for jj in rows
                s += nuv[_cell(im, jj, Nx)] + nuv[_cell(i, jj, Nx)]
            end
            out[i + (jv - 1) * ops.nvx] = s / (2 * length(rows))
        end
    end
    return out
end

function _check_viscosity(ops::ClassifiedMACOperators, nu::AbstractArray)
    length(nu) == length(ops.cell_volume) || throw(DimensionMismatch(
        "nu must have $(length(ops.cell_volume)) cell values."
    ))
    all(x -> isfinite(x) && x > 0, nu) || throw(ArgumentError(
        "The viscous operator requires finite, strictly positive viscosities."
    ))
    return nothing
end

"""
    build_classified_viscous_operator(ops, nu) -> L

Homogeneous viscous operator `L(nu)`, an approximation of
`div(2 nu sym(grad u))` on the free faces, with
`M L = -(X' diag(2 W nu) X + Y' diag(2 W nu) Y + S' diag(w nu_q) S)`. `nu`
must be finite and strictly positive.
"""
function build_classified_viscous_operator(ops::ClassifiedMACOperators, nu::AbstractArray)
    _check_viscosity(ops, nu)
    nuv = vec(nu)
    nu_q = classified_corner_viscosity(ops, nuv)
    normal = spdiagm(0 => 2 .* ops.cell_volume .* nuv)
    shear = spdiagm(0 => ops.corner_weight .* nu_q)
    gram = transpose(ops.X) * normal * ops.X +
           transpose(ops.Y) * normal * ops.Y +
           transpose(ops.S) * shear * ops.S
    return -(spdiagm(0 => inv.(ops.velocity_mass)) * gram)
end

"""
    ViscousOperatorMemo(; capacity = 2)

The last `capacity` viscous operators assembled by
[`memoized_viscous_operator`](@ref), each with a private copy of the
viscosity it was assembled from. The operator is a function of the
viscosity and of the operators of the grid (`ClassifiedMACOperators`): the
memo records the operators it was filled for (`owner`) and is emptied when
it is called with other ones (`invalidations` counts this), so a viscosity
equal bitwise to a stored one gives the stored operator only for the same
grid operators. The stored operators are shared with the caller and must not
be modified. `deepcopy` returns an empty memo.
"""
mutable struct ViscousOperatorMemo
    capacity::Int
    owner::Union{Nothing,ClassifiedMACOperators}
    viscosities::Vector{Vector{Float64}}
    operators::Vector{SparseMatrixCSC{Float64,Int}}
    hits::Int
    assemblies::Int
    invalidations::Int

    function ViscousOperatorMemo(; capacity::Integer = 2)
        capacity >= 1 || throw(ArgumentError("capacity must be positive."))
        return new(Int(capacity), nothing, Vector{Float64}[], SparseMatrixCSC{Float64,Int}[], 0, 0, 0)
    end
end

Base.deepcopy_internal(memo::ViscousOperatorMemo, ::IdDict) = ViscousOperatorMemo(capacity = memo.capacity)

"""
    memoized_viscous_operator(memo, ops, nu) -> L

[`build_classified_viscous_operator`](@ref)`(ops, nu)`, returned from `memo`
when `nu` equals bitwise a viscosity stored there for the same `ops`
(identical, `===`). A memo called with other operators is emptied first.
With `memo = nothing` the operator is assembled.
"""
memoized_viscous_operator(::Nothing, ops::ClassifiedMACOperators, nu::AbstractArray) =
    build_classified_viscous_operator(ops, nu)

function memoized_viscous_operator(memo::ViscousOperatorMemo, ops::ClassifiedMACOperators, nu::AbstractArray{Float64})
    if memo.owner !== ops
        memo.owner === nothing || (memo.invalidations += 1)
        empty!(memo.viscosities)
        empty!(memo.operators)
        memo.owner = ops
    end
    key = reinterpret(UInt64, vec(nu))
    for k in eachindex(memo.viscosities)
        if reinterpret(UInt64, memo.viscosities[k]) == key
            memo.hits += 1
            return memo.operators[k]
        end
    end
    L = build_classified_viscous_operator(ops, nu)
    memo.assemblies += 1
    L isa SparseMatrixCSC{Float64,Int} || return L
    push!(memo.viscosities, collect(Float64, vec(nu)))
    push!(memo.operators, L)
    if length(memo.viscosities) > memo.capacity
        popfirst!(memo.viscosities)
        popfirst!(memo.operators)
    end
    return L
end

raw"""
    classified_viscous_affine_load(ops, nu, b, tau) -> l

Affine part of the viscous acceleration on the free faces due to the
prescribed normal velocities `b` and the tangential traces `tau`,

l = -M^{-1} ( X' N X_P b + Y' N Y_P b + S' Q (S_P b + S_T tau) ),

so that `L u + l` is the viscous acceleration of the velocity with free part
`u`. It vanishes for zero data. The normal velocity of a wall must be zero and
the traces must vanish at the vertices of pressure faces.
"""
function classified_viscous_affine_load(ops::ClassifiedMACOperators, nu::AbstractArray, b::AbstractVector, tau::AbstractVector)
    _check_viscosity(ops, nu)
    _check_prescribed(ops, b)
    _check_traces(ops, tau)
    nuv = vec(nu)
    nu_q = classified_corner_viscosity(ops, nuv)
    normal = 2 .* ops.cell_volume .* nuv
    shear = ops.corner_weight .* nu_q
    work = transpose(ops.X) * (normal .* (ops.X_prescribed * b)) .+
           transpose(ops.Y) * (normal .* (ops.Y_prescribed * b)) .+
           transpose(ops.S) * (shear .* (ops.S_prescribed * b .+ ops.S_tangential * tau))
    return -(inv.(ops.velocity_mass) .* work)
end

# ==============================================================================
# OPEN-BOUNDARY ROWS
# ==============================================================================

"""
    classified_boundary_extrapolation(ops, z) -> Vector

Linear extrapolation `EX(z)` of a cell array to every pressure face along its
inward normal, `z_K + (z_K - z_K') d / delta`, with `K` the adjacent cell,
`K'` the next cell inwards, `d` the distance from the face to the centre of
`K` and `delta` the distance between the two centres; on a uniform grid
`(3 z_K - z_K')/2`. One value per pressure face, in the order of
`ops.pressure_faces`.
"""
function classified_boundary_extrapolation(ops::ClassifiedMACOperators, z::AbstractArray)
    length(z) == length(ops.cell_volume) || throw(DimensionMismatch(
        "z must have $(length(ops.cell_volume)) cell values."
    ))
    zv = vec(z)
    return [zv[K] + (zv[K] - zv[K2]) * r for (K, K2, r) in
            zip(ops.pressure_cell, ops.pressure_inner_cell, ops.pressure_ratio)]
end

raw"""
    classified_traction_load(ops, nu, G, p) -> Vector

Explicit acceleration of the pressure-face rows due to the open-boundary
data, one value per pressure face,

(E_\Gamma)_f = s_f \frac{2\,\mathrm{EX}(\nu G)_f - p_f}{d_f},

with `s_f = +1` for an outward normal `+x` or `+y` and `-1` otherwise, `d_f`
the half distance and `p` the pressure datum. The normal viscous traction
`2 nu d_n u_n = 2 nu G` (the tangential velocity vanishes along the face) is
extrapolated as the product `nu G`; the pressure datum is lifted out of the
homogeneous gradient `H`.
"""
function classified_traction_load(ops::ClassifiedMACOperators, nu::AbstractArray, G::AbstractArray, p::AbstractVector)
    nc = length(ops.cell_volume)
    length(nu) == length(G) == nc || throw(DimensionMismatch("nu and G must have $nc cell values."))
    length(p) == length(ops.pressure_faces) || throw(DimensionMismatch(
        "p must have one value per pressure face ($(length(ops.pressure_faces)))."
    ))
    traction = classified_boundary_extrapolation(ops, vec(nu) .* vec(G))
    T = eltype(traction)
    return [T(s) * ((2 * t - pf) / d) for (s, t, pf, d) in zip(ops.pressure_sign, traction, p, ops.pressure_half)]
end

# Normal velocity of a pressure face and its value at the centre of the
# adjacent cell, from full MAC arrays.
function _pressure_face_velocities(ops::ClassifiedMACOperators, U, V, k::Int)
    g = ops.geometry
    Nx, Ny = g.Nx, g.Ny
    K = ops.pressure_cell[k]
    i = mod1(K, Nx)
    j = (K - i) ÷ Nx + 1
    side = ops.pressure_side[k]
    if side === :left
        return U[1, j], g.wx_minus[1] * U[1, j] + g.wx_plus[1] * U[2, j]
    elseif side === :right
        return U[Nx + 1, j], g.wx_minus[Nx] * U[Nx, j] + g.wx_plus[Nx] * U[Nx + 1, j]
    elseif side === :bottom
        return V[i, 1], g.wy_minus[1] * V[i, 1] + g.wy_plus[1] * V[i, 2]
    else
        return V[i, Ny + 1], g.wy_minus[Ny] * V[i, Ny] + g.wy_plus[Ny] * V[i, Ny + 1]
    end
end

raw"""
    classified_open_face_acceleration(ops, U, V, G) -> Vector

Convective and growth part of the explicit acceleration of the pressure-face
rows, one value per pressure face,

-s_f \frac{u_f^2 - \bar u_K^2}{d_f} + G_K u_f,

with `u_f` the normal velocity of the face, `bar u_K` the normal velocity
component at the centre of the adjacent cell `K` and `d_f` the half
distance: the half-cell difference of the normal momentum flux (the
tangential flux vanishes along the face with the tangential velocity) and
the growth term `G u` of the momentum balance.
"""
function classified_open_face_acceleration(ops::ClassifiedMACOperators, U, V, G::AbstractArray)
    _check_arrays(ops, U, V)
    length(G) == length(ops.cell_volume) || throw(DimensionMismatch(
        "G must have $(length(ops.cell_volume)) cell values."
    ))
    Gv = vec(G)
    T = promote_type(eltype(U), eltype(V), eltype(Gv), eltype(ops.pressure_half))
    out = zeros(T, length(ops.pressure_faces))
    for k in eachindex(ops.pressure_faces)
        uf, ubar = _pressure_face_velocities(ops, U, V, k)
        convection = T(ops.pressure_sign[k]) * ((uf^2 - ubar^2) / ops.pressure_half[k])
        out[k] = -convection + Gv[ops.pressure_cell[k]] * uf
    end
    return out
end

# ==============================================================================
# SADDLE-POINT SYSTEMS
# ==============================================================================

function _check_saddle_arguments(ops::ClassifiedMACOperators, L::AbstractMatrix, b::Real, gamma::Real)
    (isfinite(b) && b >= 0) || throw(ArgumentError("b must be finite and non-negative."))
    (isfinite(gamma) && gamma > 0) || throw(ArgumentError("gamma must be finite and strictly positive."))
    size(L) == (ops.nfree, ops.nfree) || throw(DimensionMismatch("L must be $(ops.nfree) x $(ops.nfree)."))
    return nothing
end

raw"""
    build_classified_saddle_matrix(ops, L, b, gamma)

Sparse matrix of the constrained velocity system of a domain with at least
one pressure face,

\begin{pmatrix} I - bL & \gamma H \\ D & 0 \end{pmatrix}
\begin{pmatrix} u \\ p \end{pmatrix}
= \begin{pmatrix} r \\ g \end{pmatrix},

with `g = G - D_P b_data` the free part of the constraint. For `b >= 0`,
`gamma > 0` and `M L` symmetric negative semidefinite it is nonsingular.
A domain without pressure faces needs the gauge of
[`build_classified_gauged_saddle_matrix`](@ref).
"""
function build_classified_saddle_matrix(ops::ClassifiedMACOperators, L::AbstractMatrix, b::Real, gamma::Real)
    _is_open(ops) || throw(ArgumentError(
        "The domain has no pressure face: D H is singular and the pressure needs a gauge " *
        "(build_classified_gauged_saddle_matrix)."
    ))
    _check_saddle_arguments(ops, L, b, gamma)
    nu = size(ops.D, 2)
    nc = size(ops.D, 1)
    T = promote_type(eltype(L), typeof(b), typeof(gamma), eltype(ops.H))
    A = sparse(one(T) * I, nu, nu) - b * sparse(L)
    return [A  gamma * ops.H; ops.D  spzeros(T, nc, nc)]
end

raw"""
    build_classified_gauged_saddle_matrix(ops, L, b, gamma)

Bordered matrix of the constrained velocity system of a domain without
pressure faces, where `H 1 = 0` and the range of `D` is the `W`-orthogonal
complement of the constants:

\begin{pmatrix} I - bL & \gamma H & 0 \\ D & 0 & \mathbf 1 \\ 0 & \mathbf 1^\top W & 0 \end{pmatrix}
\begin{pmatrix} u \\ p \\ \mu \end{pmatrix}
= \begin{pmatrix} r \\ g \\ 0 \end{pmatrix}.

The last row is the gauge `<1, p>_W = 0`. Since `1' W D = 0`, the multiplier
is `mu = <1, g>_W / <1, 1>_W`: it vanishes exactly for compatible data, and
otherwise `D u = g - mu 1` would absorb the incompatibility. The matrix is
therefore used only through [`solve_classified_saddle`](@ref), which refuses
incompatible data before solving. It is nonsingular for `b >= 0`,
`gamma > 0` and `M L` symmetric negative semidefinite.
"""
function build_classified_gauged_saddle_matrix(ops::ClassifiedMACOperators, L::AbstractMatrix, b::Real, gamma::Real)
    _is_open(ops) && throw(ArgumentError(
        "The domain has pressure faces: the pressure is determined without a gauge."
    ))
    _check_saddle_arguments(ops, L, b, gamma)
    nu = size(ops.D, 2)
    nc = size(ops.D, 1)
    T = promote_type(eltype(L), typeof(b), typeof(gamma), eltype(ops.H))
    A = sparse(one(T) * I, nu, nu) - b * sparse(L)
    ones_column = sparse(ones(T, nc, 1))
    weight_row = sparse(reshape(T.(ops.cell_volume), 1, nc))
    return [A               gamma * ops.H         spzeros(T, nu, 1);
            ops.D           spzeros(T, nc, nc)    ones_column;
            spzeros(T, 1, nu)  weight_row         spzeros(T, 1, 1)]
end

"""
    classified_divergence_compatibility(ops, g) -> (defect, scale)

`defect = <1, g>_W = sum_K W_K g_K` and `scale = sum_K W_K |g_K|`. On a domain
without pressure faces `<1, D u>_W = 0` for every `u`, so the constraint
`D u = g` is solvable only if the defect vanishes.
"""
function classified_divergence_compatibility(ops::ClassifiedMACOperators, g::AbstractArray)
    length(g) == length(ops.cell_volume) || throw(DimensionMismatch(
        "g must have $(length(ops.cell_volume)) cell values."
    ))
    gv = vec(g)
    return (defect = sum(ops.cell_volume .* gv), scale = sum(ops.cell_volume .* abs.(gv)))
end

_compatibility_rtol(::Type{T}, n::Int) where {T<:AbstractFloat} = 64 * n * eps(T)
_compatibility_rtol(::Type{T}, n::Int) where {T} = zero(T)

# ==============================================================================
# REUSE OF SPARSE FACTORIZATIONS
# ==============================================================================

const _UmfpackLU = SparseArrays.UMFPACK.UmfpackLU{Float64,Int}

# Entries of the UMFPACK Info array (0-based indices of umfpack.h).
const _UMFPACK_SIZE_OF_UNIT = 3
const _UMFPACK_SYMBOLIC_SIZE = 14
const _UMFPACK_NUMERIC_SIZE = 40

raw"""
    SparseFactorizationCache(; mode = :full, release_after = 2)

Sparse LU factorizations of the systems solved by one simulation, one entry
per role (for example the predictor and corrector saddle systems, the two
resource systems and the diagnostic pressure). The cache belongs to a single
workspace.

An entry is a private copy of the matrix and its UMFPACK factorization. A
solve with a matrix that equals the stored one exactly -- the same
dimensions, column pointers and row indices and bitwise-equal values -- reuses
the factorization; any other matrix is factorized and replaces the entry. The
validity of an entry depends only on the matrix, never on the time step, the
coefficients or the history of the run, so a rejected step, a retry with
another step, a restored checkpoint or a change of a coefficient cannot reach
a stale factorization. A reused factorization returns the result of the same
UMFPACK solve with the same factors as `lu(K) \ rhs`.

Modes:

- `:none`: no reuse; every solve is `lu(K) \ rhs` and nothing is stored;
- `:numeric`: reuse of identical matrices only;
- `:full`: in addition, a new matrix with the sparsity pattern and the
  exact-zero entries of the replaced one is factorized by `lu!` into the
  replaced factorization object, which keeps its symbolic analysis (column
  ordering). The replaced entry is removed from the cache before it is
  refactorized, so no stored factorization is ever modified. That the
  symbolic analysis of UMFPACK depends only on the pattern and the zero
  entries, and therefore that this gives the factors of `lu(K)`, is an
  observed property verified by the tests, not a documented guarantee.

Memory. A role whose matrix changed at `release_after` consecutive
factorizations (for example the saddle systems with a variable viscosity)
keeps only its symbolic analysis and its matrix copy between solves: its numeric factors are
freed as soon as the solve that needed them is done. If its matrix then
repeats, the numeric factors are recomputed once from the stored copy, with
the stored symbolic analysis (`:full`) or afresh (`:numeric`), and the role
keeps them while the matrix repeats. Before a factorization replaces an
entry, the numeric factors of the replaced one are freed, so that two
numeric factorizations of a role never coexist. None of this changes a
result: every solve uses the factors of its own matrix.

`deepcopy` returns an empty cache with the same mode: the factorizations hold
C memory that `deepcopy` cannot duplicate. The counters are reported by
[`factorization_cache_statistics`](@ref).
"""
mutable struct SparseFactorizationCache
    mode::Symbol
    # Consecutive changes of a role's matrix after which its numeric factors
    # are freed between solves (`typemax(Int)`: never).
    release_after::Int
    matrices::Dict{Symbol,SparseMatrixCSC{Float64,Int}}
    factorizations::Dict{Symbol,_UmfpackLU}
    # The data (L, b, gamma, kind) a saddle entry was assembled from and the
    # grid operators it was assembled with, if it was assembled by
    # `solve_classified_saddle`; see `_saddle_source_matches`.
    sources::Dict{Symbol,Tuple{SparseMatrixCSC{Float64,Int},UInt64,UInt64,Symbol,ClassifiedMACOperators}}
    # Consecutive factorizations of a changed matrix, per role (0 after a reuse).
    misses::Dict{Symbol,Int}
    solves::Int
    reuses::Int
    factorizations_computed::Int
    symbolic_reuses::Int
    numeric_releases::Int

    function SparseFactorizationCache(; mode::Symbol = :full, release_after::Integer = 2)
        mode in (:none, :numeric, :full) || throw(ArgumentError(
            "mode must be :none, :numeric or :full; got :$mode."
        ))
        release_after >= 1 || throw(ArgumentError("release_after must be positive."))
        return new(mode, Int(release_after), Dict{Symbol,SparseMatrixCSC{Float64,Int}}(), Dict{Symbol,_UmfpackLU}(),
                   Dict{Symbol,Tuple{SparseMatrixCSC{Float64,Int},UInt64,UInt64,Symbol,ClassifiedMACOperators}}(),
                   Dict{Symbol,Int}(),
                   0, 0, 0, 0, 0)
    end
end

Base.deepcopy_internal(cache::SparseFactorizationCache, ::IdDict) =
    SparseFactorizationCache(mode = cache.mode, release_after = cache.release_after)

"""
    factorization_cache_statistics(cache) -> NamedTuple

Counters of a [`SparseFactorizationCache`](@ref): solves, reuses of a stored
factorization, factorizations computed (of which with a reused symbolic
analysis), the stored roles and the memory of the stored factors as reported
by UMFPACK (numeric and symbolic objects) and of the stored matrix copies, in
bytes.
"""
function factorization_cache_statistics(cache::SparseFactorizationCache)
    factor_bytes = 0.0
    for F in values(cache.factorizations)
        unit = F.info[_UMFPACK_SIZE_OF_UNIT + 1]
        numeric = _numeric_present(F) ? F.info[_UMFPACK_NUMERIC_SIZE + 1] : 0.0
        sizes = numeric + F.info[_UMFPACK_SYMBOLIC_SIZE + 1]
        isfinite(unit * sizes) && sizes > 0 && (factor_bytes += unit * sizes)
    end
    matrix_bytes = sum((sizeof(K.colptr) + sizeof(K.rowval) + sizeof(K.nzval) for K in values(cache.matrices)); init = 0)
    return (
        mode = cache.mode, solves = cache.solves, reuses = cache.reuses,
        factorizations = cache.factorizations_computed, symbolic_reuses = cache.symbolic_reuses,
        numeric_releases = cache.numeric_releases,
        roles = sort!(collect(keys(cache.factorizations))),
        roles_with_numeric = sort!([role for (role, F) in cache.factorizations if _numeric_present(F)]),
        factor_bytes = factor_bytes, matrix_bytes = matrix_bytes,
    )
end

"""
    empty_factorization_cache!(cache)

Release every stored factorization (their C memory is freed immediately) and
matrix copy. The counters are kept.
"""
function empty_factorization_cache!(cache::SparseFactorizationCache)
    for F in values(cache.factorizations)
        _release!(F)
    end
    empty!(cache.factorizations)
    empty!(cache.matrices)
    empty!(cache.sources)
    empty!(cache.misses)
    return cache
end

"""
    release_factorization!(cache, role)

Remove the entry `role` (its factorization is freed immediately), for a
system that will not be solved again, such as the compatible projection of
the initial velocity. Without such an entry nothing happens.
"""
release_factorization!(::Nothing, role::Symbol) = nothing

function release_factorization!(cache::SparseFactorizationCache, role::Symbol)
    F = pop!(cache.factorizations, role, nothing)
    F === nothing || _release!(F)
    pop!(cache.matrices, role, nothing)
    pop!(cache.sources, role, nothing)
    pop!(cache.misses, role, nothing)
    return nothing
end

# The cache is the only owner of its factorizations, so their UMFPACK objects
# can be freed as soon as an entry is dropped instead of waiting for the
# garbage collector, which does not see their C memory.
function _release!(F::_UmfpackLU)
    finalize(F.numeric)
    finalize(F.symbolic)
    return nothing
end

_numeric_present(F::_UmfpackLU) = F.numeric.p != C_NULL

# The stored factorization of `role`, whose matrix has just been found equal
# to the requested one. If its numeric factors were released, they are
# recomputed from the stored matrix copy.
function _stored_factorization!(cache::SparseFactorizationCache, role::Symbol)
    F = cache.factorizations[role]
    cache.misses[role] = 0
    _numeric_present(F) && return F
    K = cache.matrices[role]
    if cache.mode === :full
        try
            lu!(F, K; reuse_symbolic = true)
        catch
            release_factorization!(cache, role)
            rethrow()
        end
        cache.symbolic_reuses += 1
    else
        _release!(F)
        F = lu(K)
        cache.factorizations[role] = F
    end
    cache.factorizations_computed += 1
    return F
end

# After the solves of `role`: a role whose matrix changed at its last
# `release_after` factorizations frees its numeric factors (keeping the
# symbolic analysis and the matrix copy), since its next matrix will most
# likely differ.
_finish_use!(::Nothing, role::Symbol) = nothing

function _finish_use!(cache::SparseFactorizationCache, role::Symbol)
    F = get(cache.factorizations, role, nothing)
    if F !== nothing && get(cache.misses, role, 0) >= cache.release_after && _numeric_present(F)
        finalize(F.numeric)
        cache.numeric_releases += 1
    end
    return nothing
end

_bits_equal(a::Vector{Float64}, b::Vector{Float64}) =
    length(a) == length(b) && reinterpret(UInt64, a) == reinterpret(UInt64, b)

_same_pattern(A::SparseMatrixCSC, B::SparseMatrixCSC) =
    size(A) == size(B) && A.colptr == B.colptr && A.rowval == B.rowval

_same_matrix(A::SparseMatrixCSC{Float64,Int}, B::SparseMatrixCSC{Float64,Int}) =
    _same_pattern(A, B) && _bits_equal(A.nzval, B.nzval)

function _same_zero_entries(A::SparseMatrixCSC{Float64,Int}, B::SparseMatrixCSC{Float64,Int})
    @inbounds for k in eachindex(A.nzval, B.nzval)
        iszero(A.nzval[k]) == iszero(B.nzval[k]) || return false
    end
    return true
end

raw"""
    cached_sparse_solve(cache, role, K, rhs) -> x

`K \ rhs` by a sparse LU factorization of `K`, reused from or stored in the
entry `role` of `cache` (see [`SparseFactorizationCache`](@ref)). With
`cache = nothing` it is `lu(K) \ rhs`.
"""
function cached_sparse_solve(cache, role::Symbol, K::SparseMatrixCSC{Float64,Int}, rhs::AbstractVector{Float64})
    x = _cached_factorization(cache, role, K) \ rhs
    _finish_use!(cache, role)
    return x
end

# The factorization of `K`: fresh without a cache (or in mode :none), else
# reused from or stored in the entry `role`. Every call counts one solve.
_cached_factorization(::Nothing, role::Symbol, K::SparseMatrixCSC{Float64,Int}) = lu(K)

function _cached_factorization(cache::SparseFactorizationCache, role::Symbol, K::SparseMatrixCSC{Float64,Int})
    cache.solves += 1
    if cache.mode === :none
        cache.factorizations_computed += 1
        return lu(K)
    end
    stored = get(cache.matrices, role, nothing)
    if stored !== nothing && _same_matrix(stored, K)
        cache.reuses += 1
        return _stored_factorization!(cache, role)
    end
    # Remove the entry before anything else: a failure below leaves the role
    # empty, never holding a factorization of another matrix.
    previous = pop!(cache.factorizations, role, nothing)
    pop!(cache.matrices, role, nothing)
    pop!(cache.sources, role, nothing)
    misses = get(cache.misses, role, 0) + 1
    pop!(cache.misses, role, nothing)
    F = if cache.mode === :full && previous !== nothing && stored !== nothing &&
           _same_pattern(stored, K) && _same_zero_entries(stored, K)
        cache.symbolic_reuses += 1
        # `lu!` would replace the numeric object and leave the old factors to
        # the garbage collector; free them first.
        finalize(previous.numeric)
        try
            lu!(previous, K; reuse_symbolic = true)
        catch
            _release!(previous)
            rethrow()
        end
    else
        previous === nothing || _release!(previous)
        lu(K)
    end
    cache.factorizations_computed += 1
    cache.matrices[role] = copy(K)
    cache.factorizations[role] = F
    cache.misses[role] = misses
    return F
end

_saddle_solve(K::SparseMatrixCSC{Float64,Int}, rhs::AbstractVector{Float64}, cache = nothing, role::Symbol = :saddle) =
    cached_sparse_solve(cache, role, K, rhs)
_saddle_solve(K::AbstractMatrix, rhs::AbstractVector, cache = nothing, role::Symbol = :saddle) = Matrix(K) \ rhs

# A saddle matrix is a function of (ops, L, b, gamma) and of the kind of
# system (:open, :bordered or :pinned). When the entry `role` was assembled
# with the same grid operators (identical, `===`) from data equal bitwise to
# the present ones, its stored matrix is the matrix `build` would assemble,
# and the assembly and the comparison of the assembled matrix are skipped.
# Any other case, other grid operators included, assembles the matrix and
# goes through `_cached_factorization`, which compares it with the stored one.
function _saddle_source_matches(cache::SparseFactorizationCache, role::Symbol, ops, L, b, gamma, kind::Symbol)
    L isa SparseMatrixCSC{Float64,Int} && b isa Float64 && gamma isa Float64 || return false
    source = get(cache.sources, role, nothing)
    source === nothing && return false
    stored_L, b_bits, gamma_bits, stored_kind, stored_ops = source
    return stored_ops === ops && stored_kind === kind && b_bits == reinterpret(UInt64, b) &&
           gamma_bits == reinterpret(UInt64, gamma) && haskey(cache.factorizations, role) && _same_matrix(stored_L, L)
end

# The factorization of the saddle matrix `build(ops, L, b, gamma)` and the
# matrix itself (the stored copy when the assembly is skipped).
function _assembled_saddle_factorization(build, ops, L, b, gamma, kind::Symbol, cache, role::Symbol)
    if cache isa SparseFactorizationCache && cache.mode !== :none
        if _saddle_source_matches(cache, role, ops, L, b, gamma, kind)
            cache.solves += 1
            cache.reuses += 1
            return _stored_factorization!(cache, role), cache.matrices[role]
        end
        K = build(ops, L, b, gamma)
        F = _cached_factorization(cache, role, K)
        if L isa SparseMatrixCSC{Float64,Int} && b isa Float64 && gamma isa Float64 && haskey(cache.factorizations, role)
            cache.sources[role] = (copy(L), reinterpret(UInt64, b), reinterpret(UInt64, gamma), kind, ops)
        end
        return F, K
    end
    K = build(ops, L, b, gamma)
    return _cached_factorization(cache, role, K), K
end

function _assembled_saddle_solve(build, ops, L, b, gamma, kind::Symbol, rhs, cache, role::Symbol)
    L isa SparseMatrixCSC{Float64,Int} && b isa Float64 && gamma isa Float64 && eltype(rhs) === Float64 ||
        return _saddle_solve(build(ops, L, b, gamma), rhs, cache, role)
    F, _ = _assembled_saddle_factorization(build, ops, L, b, gamma, kind, cache, role)
    x = F \ rhs
    _finish_use!(cache, role)
    return x
end

# ------------------------------------------------------------------------------
# Closed domains through a pinned pressure
# ------------------------------------------------------------------------------

# The cell whose pressure is pinned (the first of largest volume) and the
# value added to its diagonal entry (the largest |D| entry, the scale of the
# divergence rows).
_pinned_cell(ops::ClassifiedMACOperators) = argmax(ops.cell_volume)
_pinned_value(ops::ClassifiedMACOperators) = Float64(maximum(abs, nonzeros(sparse(ops.D))))

raw"""
The matrix `[I - bL  gamma H; D  0] + v e_k e_k'` of a domain without
pressure faces: the bordered matrix of
[`build_classified_gauged_saddle_matrix`](@ref) without its border, and the
value `v` added to the diagonal entry of the pressure of cell `k`
(`_pinned_cell`, `_pinned_value`). It is nonsingular: the null vector
`(0, 1)` of the unbordered matrix and its left null vector `(0, W 1)` have
nonzero entries `1` and `W_k` at the pressure of cell `k`.
"""
function _build_pinned_saddle_matrix(ops::ClassifiedMACOperators, L::AbstractMatrix, b::Real, gamma::Real)
    _check_saddle_arguments(ops, L, b, gamma)
    nu = size(ops.D, 2)
    nc = size(ops.D, 1)
    T = promote_type(eltype(L), typeof(b), typeof(gamma), eltype(ops.H))
    A = sparse(one(T) * I, nu, nu) - b * sparse(L)
    K = [A  gamma * ops.H; ops.D  spzeros(T, nc, nc)]
    k = nu + _pinned_cell(ops)
    K[k, k] = K[k, k] + _pinned_value(ops)
    return K
end

raw"""
Solution of the bordered system of a domain without pressure faces,

    [A_s  e] [x ]   [rhs]
    [f'   0] [mu] = [ h ],      A_s = [I - bL  gamma H; D  0],

(`e` the column of ones of the divergence rows, `f` the cell volumes of the
pressure columns, `h = 0` the gauge) with the factorization of the pinned
matrix `A_r = A_s + v e_k e_k'` instead of the bordered one. With
`b = A_r^{-1} e`, `c = A_r^{-1} (v e_k)` and `a = A_r^{-1} rhs`, the solution
is `x = a - mu b + s c` with `(mu, s)` from the two scalar conditions
`f'x = h` and `e_k'x = s`; this is the solution of the bordered system in
exact arithmetic. One step of iterative refinement with the residual of the
bordered system follows (always one, so the result does not depend on a
tolerance); it removes the effect of the conditioning of `A_r` in the
direction of the null vector. The derivation (invertibility of `A_r` and of
the 2×2 system, recovery of the bordered solution, gauge and refinement) is
in `benchmarks/performance/closed_domain_solver.md`.
"""
function _pinned_bordered_solve(F, A_r, ops::ClassifiedMACOperators, rhs::AbstractVector{Float64})
    nu, nc = ops.nfree, length(ops.cell_volume)
    m = nu + nc
    k = nu + _pinned_cell(ops)
    v = _pinned_value(ops)
    e = zeros(m)
    e[nu + 1:m] .= 1.0
    f = zeros(m)
    f[nu + 1:m] .= ops.cell_volume
    pin = zeros(m)
    pin[k] = v
    bvec = F \ e
    cvec = F \ pin
    system = [-dot(f, bvec)  dot(f, cvec); -bvec[k]  (cvec[k] - 1.0)]
    function bordered(main, gauge)
        a = F \ main
        mu, s = system \ [gauge - dot(f, a), -a[k]]
        return a .- mu .* bvec .+ s .* cvec, mu
    end
    x, mu = bordered(rhs, 0.0)
    # Residual of the bordered system: A_s x = A_r x - v e_k x_k.
    As_x = A_r * x
    As_x[k] -= v * x[k]
    dx, dmu = bordered(rhs .- As_x .- mu .* e, -dot(f, x))
    return x .+ dx, mu + dmu
end

"""
    solve_classified_saddle(ops, L, b, gamma, r, g; rtol, atol=0, factorizations=nothing,
                            role=:saddle, closed_solver=:bordered) -> (u, p, multiplier)

Solve `(I - b L) u + gamma H p = r`, `D u = g`. With a pressure face the
system of [`build_classified_saddle_matrix`](@ref) is solved and
`multiplier = 0`. Without pressure faces the constraint data must be
compatible, `|<1, g>_W| <= atol + rtol sum_K W_K |g_K|`, otherwise an
`ArgumentError` is raised before any solve; the gauged system is then solved,
`p` satisfies `<1, p>_W = 0`, and the multiplier of the bordered row, zero in
exact arithmetic, is returned. In floating point `rtol` defaults to
`64 n eps`, with `n` the number of cells, a bound on the rounding of the
weighted sum; in exact arithmetic the data must be compatible exactly.

The system is solved by a sparse LU factorization; with a
[`SparseFactorizationCache`](@ref) `factorizations`, the factorization is
reused from, or stored in, its entry `role`.

`closed_solver` selects how the gauged system of a domain without pressure
faces is solved: `:bordered` (the default) factorizes the bordered matrix;
`:pinned` factorizes the unbordered matrix with one pinned pressure, which
has no dense row or column and is much cheaper on fine grids, and recovers
the solution of the bordered system from it exactly in exact arithmetic,
followed by one step of iterative refinement. The two agree up to rounding,
not bitwise.
"""
function solve_classified_saddle(
    ops::ClassifiedMACOperators,
    L::AbstractMatrix,
    b::Real,
    gamma::Real,
    r::AbstractVector,
    g::AbstractArray;
    rtol = nothing,
    atol::Real = 0,
    factorizations = nothing,
    role::Symbol = :saddle,
    closed_solver::Symbol = :bordered,
)
    closed_solver in (:bordered, :pinned) || throw(ArgumentError(
        "closed_solver must be :bordered or :pinned; got :$closed_solver."
    ))
    nu, nc = ops.nfree, length(ops.cell_volume)
    length(r) == nu || throw(DimensionMismatch("r must have length $nu."))
    length(g) == nc || throw(DimensionMismatch("g must have $nc cell values."))
    if _is_open(ops)
        solution = _assembled_saddle_solve(build_classified_saddle_matrix, ops, L, b, gamma, :open,
                                           vcat(r, vec(g)), factorizations, role)
        return (u = solution[1:nu], p = solution[nu + 1:end], multiplier = zero(eltype(solution)))
    end
    compatibility = classified_divergence_compatibility(ops, g)
    T = typeof(compatibility.scale)
    tolerance = atol + (rtol === nothing ? _compatibility_rtol(T, nc) : rtol) * compatibility.scale
    abs(compatibility.defect) <= tolerance || throw(ArgumentError(
        "Incompatible divergence data on a domain without pressure faces: <1, g>_W = " *
        "$(compatibility.defect) exceeds the tolerance $tolerance (scale $(compatibility.scale)). " *
        "The net prescribed outflow must equal the integral of the growth source."
    ))
    if closed_solver === :pinned && L isa SparseMatrixCSC{Float64,Int} && eltype(r) === Float64 &&
       eltype(g) === Float64 && b isa Float64 && gamma isa Float64
        F, A_r = _assembled_saddle_factorization(_build_pinned_saddle_matrix, ops, L, b, gamma, :pinned,
                                                 factorizations, role)
        x, mu = _pinned_bordered_solve(F, A_r, ops, vcat(r, vec(g)))
        _finish_use!(factorizations, role)
        return (u = x[1:nu], p = x[nu + 1:nu + nc], multiplier = mu)
    end
    solution = _assembled_saddle_solve(build_classified_gauged_saddle_matrix, ops, L, b, gamma, :bordered,
                                       vcat(r, vec(g), zero(eltype(r))), factorizations, role)
    return (u = solution[1:nu], p = solution[nu + 1:nu + nc], multiplier = solution[end])
end

"""
    solve_classified_pressure(ops, rhs; scale, rtol, atol=0, factorizations=nothing,
                              role=:pressure) -> (p, multiplier)

Solve `D H p = rhs` for a cell array `rhs`. With a pressure face `D H` is
invertible and `multiplier = 0`. Without pressure faces `H 1 = 0` and the
range of `D H` is the `W`-orthogonal complement of the constants: the
right-hand side must be compatible, `|<1, rhs>_W| <= atol + rtol * scale`,
otherwise an `ArgumentError` is raised before any solve. The bordered system

    [D H  1; 1' W  0] [p; mu] = [rhs; 0]

is then solved, so that `<1, p>_W = 0`, and the multiplier `mu`, equal to
`<1, rhs>_W / <1, 1>_W` and therefore zero in exact arithmetic for compatible
data, is returned. `scale` bounds the magnitude of the terms whose rounding
enters the weighted sum; it defaults to `sum_K W_K |rhs_K|`, which is too
small when `rhs` is the divergence `D w` of a large field `w` with cancelling
face fluxes (then pass `sum_K W_K (|D| |w|)_K`). In floating point `rtol`
defaults to `64 n eps`, with `n` the number of cells; in exact arithmetic the
data must be compatible exactly. With a [`SparseFactorizationCache`](@ref)
`factorizations`, the factorization of the (static) matrix is reused from, or
stored in, its entry `role`.
"""
function solve_classified_pressure(
    ops::ClassifiedMACOperators,
    rhs::AbstractVector;
    scale = nothing,
    rtol = nothing,
    atol::Real = 0,
    factorizations = nothing,
    role::Symbol = :pressure,
)
    nc = length(ops.cell_volume)
    length(rhs) == nc || throw(DimensionMismatch("rhs must have $nc cell values."))
    DH = sparse(ops.D * ops.H)
    if _is_open(ops)
        return (p = _saddle_solve(DH, rhs, factorizations, role), multiplier = zero(eltype(rhs)))
    end
    compatibility = classified_divergence_compatibility(ops, rhs)
    T = typeof(compatibility.scale)
    bound = scale === nothing ? compatibility.scale : T(scale)
    tolerance = atol + (rtol === nothing ? _compatibility_rtol(T, nc) : rtol) * bound
    abs(compatibility.defect) <= tolerance || throw(ArgumentError(
        "Incompatible pressure data on a domain without pressure faces: <1, rhs>_W = " *
        "$(compatibility.defect) exceeds the tolerance $tolerance (scale $bound). " *
        "The gauge multiplier does not absorb incompatible data."
    ))
    weight_row = sparse(reshape(T.(ops.cell_volume), 1, nc))
    K = [DH  sparse(ones(T, nc, 1)); weight_row  spzeros(T, 1, 1)]
    solution = _saddle_solve(K, vcat(rhs, zero(T)), factorizations, role)
    return (p = solution[1:nc], multiplier = solution[end])
end

# ==============================================================================
# BOUNDARY FLUXES
# ==============================================================================

"""
    classified_boundary_velocity_flux(ops, U, V) -> NamedTuple

Integrated outward normal velocity through each bounded side (`left`,
`right`, `bottom`, `top`, zero for a periodic side) and in total, over every
boundary face, prescribed or free. For a velocity with `D u + D_P b = g` it
equals `sum_K W_K g_K` (discrete divergence theorem).
"""
function classified_boundary_velocity_flux(ops::ClassifiedMACOperators, U, V)
    _check_arrays(ops, U, V)
    g = ops.geometry
    Nx, Ny = g.Nx, g.Ny
    T = promote_type(eltype(U), eltype(V), eltype(g.dx_c))
    left = right = bottom = top = zero(T)
    if !g.periodic_x
        for j in 1:Ny
            left -= g.dy_c[j] * U[1, j]
            right += g.dy_c[j] * U[Nx + 1, j]
        end
    end
    if !g.periodic_y
        for i in 1:Nx
            bottom -= g.dx_c[i] * V[i, 1]
            top += g.dx_c[i] * V[i, Ny + 1]
        end
    end
    return (left = left, right = right, bottom = bottom, top = top, total = left + right + bottom + top)
end

# ==============================================================================
# RESOURCE TRANSPORT
# ==============================================================================

_harmonic_mean(a, b) = 2 * a * b / (a + b)

function _side_data(data::NamedTuple, side::Symbol, n::Int, name::AbstractString)
    haskey(data, side) || return nothing
    values = getfield(data, side)
    values === nothing && return nothing
    length(values) == n || throw(DimensionMismatch("$name.$side must have $n values."))
    all(isfinite, values) || throw(ArgumentError("$name.$side must be finite."))
    return values
end

function _check_side_keys(data::NamedTuple, name::AbstractString)
    for k in keys(data)
        k in SIDES || throw(ArgumentError("$name has an unknown side $k; the sides are $(SIDES)."))
    end
    return nothing
end

# Boundary faces of the bounded sides in assembly order: the bottom and top
# faces of each column, then the left and right faces of each row. Each entry
# is (side, class, index along the side, cell i, cell j, outward sign, area,
# half distance, outward normal velocity).
function _resource_boundary_faces(g::ClassifiedMACGeometry, U, V)
    Nx, Ny = g.Nx, g.Ny
    T = promote_type(eltype(g.dx_c), eltype(U), eltype(V))
    faces = Tuple{Symbol,Symbol,Int,Int,Int,Int,T,T,T}[]
    if !g.periodic_y
        for i in 1:Nx
            push!(faces, (:bottom, g.bottom[i], i, i, 1, -1, g.dx_c[i], g.dy_f[1] / 2, -V[i, 1]))
            push!(faces, (:top, g.top[i], i, i, Ny, 1, g.dx_c[i], g.dy_f[Ny + 1] / 2, V[i, Ny + 1]))
        end
    end
    if !g.periodic_x
        for j in 1:Ny
            push!(faces, (:left, g.left[j], j, 1, j, -1, g.dy_c[j], g.dx_f[1] / 2, -U[1, j]))
            push!(faces, (:right, g.right[j], j, Nx, j, 1, g.dy_c[j], g.dx_f[Nx + 1] / 2, U[Nx + 1, j]))
        end
    end
    return faces
end

function _check_resource_data(g::ClassifiedMACGeometry, inflow::NamedTuple, dirichlet::NamedTuple)
    _check_side_keys(inflow, "inflow")
    _check_side_keys(dirichlet, "dirichlet")
    lengths = (left = g.Ny, right = g.Ny, bottom = g.Nx, top = g.Nx)
    periodic = (left = g.periodic_x, right = g.periodic_x, bottom = g.periodic_y, top = g.periodic_y)
    data_in = Dict{Symbol,Any}()
    data_D = Dict{Symbol,Any}()
    for side in SIDES
        n = getfield(lengths, side)
        if getfield(periodic, side)
            (_side_data(inflow, side, n, "inflow") === nothing && _side_data(dirichlet, side, n, "dirichlet") === nothing) ||
                throw(ArgumentError("The $side side is periodic and takes no resource data."))
            continue
        end
        data_in[side] = _side_data(inflow, side, n, "inflow")
        data_D[side] = _side_data(dirichlet, side, n, "dirichlet")
        classes = getproperty(g, side)
        (any(!=(:wall), classes) && data_in[side] === nothing) && throw(ArgumentError(
            "The $side side has inlet or pressure faces and needs the inflow resource values inflow.$side."
        ))
    end
    return data_in, data_D
end

raw"""
    assemble_classified_resource_operator(ops, U, V, diffusivity, consumption;
                                          inflow=(;), dirichlet=(;), consumption_atol=0) -> (A, s)

Frozen resource operator of a classified rectangle in mass form,
`dm/dt = A m + s` with `m_K = |K| c_K`, built as
`ResourceTransport.assemble_resource_mass_operator` face by face. An interior
face oriented from `K` to `K'` (periodic seams included) carries
`Phi_f(y) = Q^+ y_K + Q^- y_K' + T_f (y_K - y_K')` with the harmonic
conductance. A boundary face of `K` carries the outward flux

\Phi_f(y) = Q^+ y_K + Q^- c_{\mathrm{in},f} + T_f (y_K - c_{D,f}),

where `Q = |f| u_f n_f` uses the full MAC arrays, prescribed normal velocities
included (walls must have zero normal velocity there; their advective part
is absent), `c_in` is the inflow value (`inflow`, required on every side with
an inlet or a pressure face) and `T_f = |f| D_K / d` with `d` the distance
from the centre to the side for Dirichlet data (`dirichlet`, all faces of the
side), `T_f = 0` otherwise. Data are named tuples with one vector per side
(`left`, `right`: `Ny` values; `bottom`, `top`: `Nx` values). The consumption
coefficient is treated as in the channel assembly.

For a non-negative consumption coefficient and non-negative data, `A` has
non-negative off-diagonal entries and non-positive column sums, and `s >= 0`.
On an x-periodic channel with a wall at the bottom and pressure faces at the
top, `(A, s)` is the channel operator, with the entries pushed in the same
order.
"""
function assemble_classified_resource_operator(
    ops::ClassifiedMACOperators,
    U,
    V,
    diffusivity,
    consumption;
    inflow::NamedTuple = NamedTuple(),
    dirichlet::NamedTuple = NamedTuple(),
    consumption_atol::Real = 0,
)
    g = ops.geometry
    Nx, Ny = g.Nx, g.Ny
    _check_arrays(ops, U, V)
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
    _check_prescribed(ops, classified_prescribed_velocity(ops, U, V))
    data_in, data_D = _check_resource_data(g, inflow, dirichlet)

    T = promote_type(eltype(U), eltype(V), eltype(diffusivity), eltype(consumption), eltype(g.dx_c))
    for v in Iterators.flatten((values(data_in), values(data_D)))
        v === nothing || (T = promote_type(T, eltype(v)))
    end

    nc = Nx * Ny
    cell(i, j) = i + (j - 1) * Nx
    volume(i, j) = g.dx_c[i] * g.dy_c[j]
    rows, cols, vals = Int[], Int[], T[]
    s = zeros(T, nc)
    entry!(r, c, v) = (push!(rows, r); push!(cols, c); push!(vals, v))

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
        (g.periodic_x || i > 1) &&
            interior_face!(_wrap(i - 1, Nx), j, i, j, U[i, j], g.dy_c[j], g.dx_f[i])
        (g.periodic_y || j > 1) &&
            interior_face!(i, _wrap(j - 1, Ny), i, j, V[i, j], g.dx_c[i], g.dy_f[j])
    end

    for (side, class, k, i, j, _, area, half, outward) in _resource_boundary_faces(g, U, V)
        K = cell(i, j)
        c_D = data_D[side]
        if class === :wall
            if c_D !== nothing
                Tf = area * diffusivity[i, j] / half
                entry!(K, K, -Tf / volume(i, j))
                s[K] += Tf * c_D[k]
            end
        else
            Q = area * outward
            Qp, Qm = max(Q, zero(Q)), min(Q, zero(Q))
            Tf = c_D === nothing ? zero(T) : area * diffusivity[i, j] / half
            entry!(K, K, -(Qp + Tf) / volume(i, j))
            s[K] += -Qm * data_in[side][k]
            c_D === nothing || (s[K] += Tf * c_D[k])
        end
    end

    for j in 1:Ny, i in 1:Nx
        entry!(cell(i, j), cell(i, j), -consumption[i, j])
    end

    return sparse(rows, cols, vals, nc, nc), s
end

"""
    classified_resource_boundary_transfers(ops, U, V, y, diffusivity; inflow=(;), dirichlet=(;))

Outward resource transfers through the boundary faces at the state `y`, with
the data of [`assemble_classified_resource_operator`](@ref): the advective
transfer `Q^+ y_K + Q^- c_in` (inlet and pressure faces) and the diffusive
transfer `T_f (y_K - c_D)` (Dirichlet sides), by side (`advective`,
`diffusive`) and in total (`total`). The diffusive transfers are also summed
by face class: `diffusive_wall` over the wall faces and `diffusive_open` over
the inlet and pressure faces. The cell sum of `A W y + s` equals minus the
consumption minus the total transfer.
"""
function classified_resource_boundary_transfers(
    ops::ClassifiedMACOperators,
    U,
    V,
    y,
    diffusivity;
    inflow::NamedTuple = NamedTuple(),
    dirichlet::NamedTuple = NamedTuple(),
)
    g = ops.geometry
    _check_arrays(ops, U, V)
    size(y) == size(diffusivity) == (g.Nx, g.Ny) || throw(DimensionMismatch(
        "y and diffusivity must have size $((g.Nx, g.Ny))."
    ))
    data_in, data_D = _check_resource_data(g, inflow, dirichlet)
    T = promote_type(eltype(U), eltype(V), eltype(y), eltype(diffusivity), eltype(g.dx_c))
    advective = Dict(side => zero(T) for side in SIDES)
    diffusive = Dict(side => zero(T) for side in SIDES)
    diffusive_wall = zero(T)
    diffusive_open = zero(T)
    for (side, class, k, i, j, _, area, half, outward) in _resource_boundary_faces(g, U, V)
        if class !== :wall
            Q = area * outward
            advective[side] += max(Q, zero(Q)) * y[i, j] + min(Q, zero(Q)) * data_in[side][k]
        end
        c_D = data_D[side]
        if c_D !== nothing
            transfer = area * diffusivity[i, j] / half * (y[i, j] - c_D[k])
            diffusive[side] += transfer
            class === :wall ? (diffusive_wall += transfer) : (diffusive_open += transfer)
        end
    end
    adv = NamedTuple{SIDES}(Tuple(advective[s] for s in SIDES))
    dif = NamedTuple{SIDES}(Tuple(diffusive[s] for s in SIDES))
    return (advective = adv, diffusive = dif, total = sum(values(adv)) + sum(values(dif)),
            diffusive_wall = diffusive_wall, diffusive_open = diffusive_open)
end

end # module ClassifiedBoundaryOperators

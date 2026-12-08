raw"""
    OpenChannelOperators

Constraint, mass and viscous operators of a staggered MAC discretization on a
channel that is periodic in `x`, bounded below by a no-slip wall `Gamma_0`
and above by an open boundary `Gamma`. On `Gamma` the tangential velocity
vanishes, the pressure is prescribed, and the normal velocity is free.

Unknowns. The velocity vector `u` contains the horizontal velocities
`U[i, j]` on the left faces of the cells `(i, j)`, `1 <= i <= Nx`,
`1 <= j <= Ny` (the duplicated periodic face `U[Nx + 1, j]` is identified with
`U[1, j]`), followed by the vertical velocities on the upper faces of the same
cells, i.e. `V[i, j + 1]` in the full MAC array. The wall velocity `V[i, 1]`
is zero and is not an unknown; the outlet velocities `V[i, Ny + 1]` are.
Cell arrays are ordered with `i` fastest.

Operators. With the cell volumes `W` and the velocity control volumes `M`,
whose outlet entries are half volumes between the last cell centre and
`Gamma`,

- `D` is the discrete divergence (face fluxes over cell volumes);
- `H` is the homogeneous pressure gradient, whose outlet row is the
  difference between the zero boundary value and the last cell value over the
  half distance;
- `M H = -D' W` (adjointness), `D` has full row rank and `D H` is
  invertible, so no pressure gauge is needed;
- the viscous operator `L(nu)` is assembled from the normal strain rates
  `X`, `Y` at cell centres and the shear rates `S` at the cell corners,
  including the wall corners (zero velocity at half distance) and the outlet
  corners (zero tangential velocity on `Gamma`), as

  M L(nu) = -( X' diag(2 W nu) X + Y' diag(2 W nu) Y + S' diag(w nu_q) S ),

  where `w` are the corner control areas (halved on `Gamma_0` and `Gamma`)
  and `nu_q` is the arithmetic mean of the cell viscosities adjacent to each
  corner. Hence `M L` is symmetric and negative semidefinite, and `L` has no
  affine part: the open-boundary traction and the pressure datum enter only
  through [`open_channel_outlet_traction_load`](@ref).

All geometric quantities are read from [`OpenChannelGeometry`](@ref), which
is built from `MeshMetrics`. On uniform grids of square cells (the
configuration accepted by the structure-preserving predictor-corrector, of
which the `N x N` grid of the unit square is a case), these operators are
those of the scheme (`D`, `H`, `M`, `W` and the rows of `L` given in the
scheme documentation); other channel geometries are representable but have
not been verified with the scheme.
Assembly is generic in the number type, so that the exact identities can be
checked in rational arithmetic.
"""
module OpenChannelOperators

using LinearAlgebra
using SparseArrays
using ..MeshGeneration

export OpenChannelGeometry,
       OpenChannelMACOperators,
       build_open_channel_operators,
       open_channel_velocity_vector,
       open_channel_velocity_arrays!,
       open_channel_corner_viscosity,
       build_open_channel_viscous_operator,
       top_boundary_extrapolation,
       open_channel_outlet_traction_load,
       build_open_channel_saddle_matrix

# ==============================================================================
# GEOMETRY AND LAYOUT
# ==============================================================================

"""
    OpenChannelGeometry(metrics)
    OpenChannelGeometry(Nx, Ny, dx_c, dy_c, dx_f, dy_f)

Spacings of an x-periodic channel, with the conventions of `MeshMetrics`:
`dx_c`, `dy_c` are cell widths and heights; `dx_f[i]` is the x-distance
between the centres of cells `i - 1` and `i` (periodically wrapped);
`dy_f[j]` is the y-distance between the centres of rows `j - 1` and `j`, and
at the two boundaries twice the distance between the boundary and the
adjacent centre.
"""
struct OpenChannelGeometry{T<:Real}
    Nx::Int
    Ny::Int
    dx_c::Vector{T}
    dy_c::Vector{T}
    dx_f::Vector{T}
    dy_f::Vector{T}

    function OpenChannelGeometry(
        Nx::Integer,
        Ny::Integer,
        dx_c::AbstractVector{T},
        dy_c::AbstractVector{T},
        dx_f::AbstractVector{T},
        dy_f::AbstractVector{T},
    ) where {T<:Real}
        Nx >= 1 || throw(ArgumentError("The channel needs at least one cell column."))
        Ny >= 2 || throw(ArgumentError("The channel needs at least two cell rows."))
        length(dx_c) == Nx || throw(DimensionMismatch("dx_c must have length Nx = $Nx."))
        length(dy_c) == Ny || throw(DimensionMismatch("dy_c must have length Ny = $Ny."))
        length(dx_f) == Nx + 1 || throw(DimensionMismatch("dx_f must have length Nx + 1 = $(Nx + 1)."))
        length(dy_f) == Ny + 1 || throw(DimensionMismatch("dy_f must have length Ny + 1 = $(Ny + 1)."))
        for (name, v) in (("dx_c", dx_c), ("dy_c", dy_c), ("dx_f", dx_f), ("dy_f", dy_f))
            all(x -> isfinite(x) && x > 0, v) || throw(ArgumentError(
                "$name must contain finite, strictly positive spacings."
            ))
        end
        return new{T}(Int(Nx), Int(Ny), collect(dx_c), collect(dy_c), collect(dx_f), collect(dy_f))
    end
end

function OpenChannelGeometry(metrics::MeshMetrics)
    (metrics.periodic_x && !metrics.periodic_y) || throw(ArgumentError(
        "An open channel must be periodic in x and bounded in y."
    ))
    return OpenChannelGeometry(
        metrics.Nx,
        metrics.Ny,
        Float64.(metrics.dx_c),
        Float64.(metrics.dy_c),
        Float64.(metrics.dx_f),
        Float64.(metrics.dy_f),
    )
end

@inline _cell(i, j, Nx) = i + (j - 1) * Nx
@inline _uidx(i, j, Nx) = i + (j - 1) * Nx
@inline _vidx(i, j, Nx, Ny) = Nx * Ny + i + (j - 1) * Nx
@inline _corner(i, j, Nx) = i + j * Nx          # j = 0, ..., Ny
@inline _wrap(i, Nx) = mod1(i, Nx)

# Half distance between the outlet and the centres of the top row, and between
# the wall and the centres of the bottom row.
_outlet_half(g::OpenChannelGeometry) = g.dy_f[g.Ny + 1] / 2
_wall_half(g::OpenChannelGeometry) = g.dy_f[1] / 2

"""
Static operators of an open channel; see the module documentation.

Fields: `geometry`, `D` (cells x velocities), `H` (velocities x cells),
`velocity_mass` (diagonal of `M`), `cell_volume` (diagonal of `W`), the
strain-rate maps `X`, `Y` (cells x velocities) and `S` (corners x velocities),
and `corner_weight` (corner control areas).
"""
struct OpenChannelMACOperators{T<:Real}
    geometry::OpenChannelGeometry{T}
    D::SparseMatrixCSC{T,Int}
    H::SparseMatrixCSC{T,Int}
    velocity_mass::Vector{T}
    cell_volume::Vector{T}
    X::SparseMatrixCSC{T,Int}
    Y::SparseMatrixCSC{T,Int}
    S::SparseMatrixCSC{T,Int}
    corner_weight::Vector{T}
end

"""
    build_open_channel_operators(metrics_or_geometry) -> OpenChannelMACOperators

Assemble `D`, `H`, `M`, `W` and the strain-rate maps of an open channel.
"""
build_open_channel_operators(metrics::MeshMetrics) =
    build_open_channel_operators(OpenChannelGeometry(metrics))

function build_open_channel_operators(g::OpenChannelGeometry{T}) where {T}
    Nx, Ny = g.Nx, g.Ny
    nc = Nx * Ny
    nu = 2 * nc
    one_T = one(T)

    # Normal strain rates X = d_x u and Y = d_y v at cell centres.
    IX, JX, VX = Int[], Int[], T[]
    IY, JY, VY = Int[], Int[], T[]
    for j in 1:Ny, i in 1:Nx
        row = _cell(i, j, Nx)
        push!(IX, row, row)
        push!(JX, _uidx(_wrap(i + 1, Nx), j, Nx), _uidx(i, j, Nx))
        push!(VX, one_T / g.dx_c[i], -one_T / g.dx_c[i])
        push!(IY, row); push!(JY, _vidx(i, j, Nx, Ny)); push!(VY, one_T / g.dy_c[j])
        if j > 1
            push!(IY, row); push!(JY, _vidx(i, j - 1, Nx, Ny)); push!(VY, -one_T / g.dy_c[j])
        end
    end
    X = sparse(IX, JX, VX, nc, nu)
    Y = sparse(IY, JY, VY, nc, nu)
    D = X + Y

    # Homogeneous pressure gradient.
    IH, JH, VH = Int[], Int[], T[]
    for j in 1:Ny, i in 1:Nx
        row = _uidx(i, j, Nx)
        push!(IH, row, row)
        push!(JH, _cell(i, j, Nx), _cell(_wrap(i - 1, Nx), j, Nx))
        push!(VH, one_T / g.dx_f[i], -one_T / g.dx_f[i])
        row = _vidx(i, j, Nx, Ny)
        if j < Ny
            push!(IH, row, row)
            push!(JH, _cell(i, j + 1, Nx), _cell(i, j, Nx))
            push!(VH, one_T / g.dy_f[j + 1], -one_T / g.dy_f[j + 1])
        else
            push!(IH, row); push!(JH, _cell(i, Ny, Nx)); push!(VH, -one_T / _outlet_half(g))
        end
    end
    H = sparse(IH, JH, VH, nu, nc)

    # Control volumes.
    velocity_mass = zeros(T, nu)
    cell_volume = zeros(T, nc)
    for j in 1:Ny, i in 1:Nx
        cell_volume[_cell(i, j, Nx)] = g.dx_c[i] * g.dy_c[j]
        velocity_mass[_uidx(i, j, Nx)] = g.dx_f[i] * g.dy_c[j]
        velocity_mass[_vidx(i, j, Nx, Ny)] = g.dx_c[i] * (j < Ny ? g.dy_f[j + 1] : _outlet_half(g))
    end

    # Shear rates at the corners ((i - 1/2) column of x-faces, level j = 0..Ny)
    # with zero velocity on the wall and zero tangential velocity on Gamma.
    IS, JS, VS = Int[], Int[], T[]
    corner_weight = zeros(T, Nx * (Ny + 1))
    for j in 0:Ny, i in 1:Nx
        row = _corner(i, j, Nx)
        if j == 0
            push!(IS, row); push!(JS, _uidx(i, 1, Nx)); push!(VS, one_T / _wall_half(g))
            corner_weight[row] = g.dx_f[i] * _wall_half(g)
            continue
        end
        if j < Ny
            push!(IS, row, row)
            push!(JS, _uidx(i, j + 1, Nx), _uidx(i, j, Nx))
            push!(VS, one_T / g.dy_f[j + 1], -one_T / g.dy_f[j + 1])
            corner_weight[row] = g.dx_f[i] * g.dy_f[j + 1]
        else
            push!(IS, row); push!(JS, _uidx(i, Ny, Nx)); push!(VS, -one_T / _outlet_half(g))
            corner_weight[row] = g.dx_f[i] * _outlet_half(g)
        end
        push!(IS, row, row)
        push!(JS, _vidx(i, j, Nx, Ny), _vidx(_wrap(i - 1, Nx), j, Nx, Ny))
        push!(VS, one_T / g.dx_f[i], -one_T / g.dx_f[i])
    end
    S = sparse(IS, JS, VS, Nx * (Ny + 1), nu)

    return OpenChannelMACOperators{T}(g, D, H, velocity_mass, cell_volume, X, Y, S, corner_weight)
end

"""
    open_channel_velocity_vector(ops, U, V) -> u

Gather the velocity unknowns from full MAC arrays `U` (`(Nx + 1) x Ny`) and
`V` (`Nx x (Ny + 1)`). The duplicated periodic face and the wall velocity are
not read.
"""
function open_channel_velocity_vector(ops::OpenChannelMACOperators, U, V)
    g = ops.geometry
    Nx, Ny = g.Nx, g.Ny
    size(U) == (Nx + 1, Ny) || throw(DimensionMismatch("U must have size $((Nx + 1, Ny))."))
    size(V) == (Nx, Ny + 1) || throw(DimensionMismatch("V must have size $((Nx, Ny + 1))."))
    T = promote_type(eltype(U), eltype(V))
    u = zeros(T, 2 * Nx * Ny)
    for j in 1:Ny, i in 1:Nx
        u[_uidx(i, j, Nx)] = U[i, j]
        u[_vidx(i, j, Nx, Ny)] = V[i, j + 1]
    end
    return u
end

"""
    open_channel_velocity_arrays!(U, V, ops, u)

Scatter the velocity unknowns into full MAC arrays, writing the duplicated
periodic face `U[Nx + 1, :] = U[1, :]` and the wall velocity `V[:, 1] = 0`.
"""
function open_channel_velocity_arrays!(U, V, ops::OpenChannelMACOperators, u::AbstractVector)
    g = ops.geometry
    Nx, Ny = g.Nx, g.Ny
    size(U) == (Nx + 1, Ny) || throw(DimensionMismatch("U must have size $((Nx + 1, Ny))."))
    size(V) == (Nx, Ny + 1) || throw(DimensionMismatch("V must have size $((Nx, Ny + 1))."))
    length(u) == 2 * Nx * Ny || throw(DimensionMismatch("u must have length $(2 * Nx * Ny)."))
    for j in 1:Ny, i in 1:Nx
        U[i, j] = u[_uidx(i, j, Nx)]
        V[i, j + 1] = u[_vidx(i, j, Nx, Ny)]
    end
    for j in 1:Ny
        U[Nx + 1, j] = U[1, j]
    end
    for i in 1:Nx
        V[i, 1] = zero(eltype(V))
    end
    return U, V
end

# ==============================================================================
# VISCOUS OPERATOR
# ==============================================================================

"""
    open_channel_corner_viscosity(ops, nu) -> nu_q

Arithmetic mean of the cell viscosities adjacent to each corner: four cells in
the interior, the two cells of the adjacent row on `Gamma_0` and on `Gamma`.
`nu` is a cell array (matrix `Nx x Ny` or vector in cell order).
"""
function open_channel_corner_viscosity(ops::OpenChannelMACOperators, nu::AbstractArray)
    g = ops.geometry
    Nx, Ny = g.Nx, g.Ny
    length(nu) == Nx * Ny || throw(DimensionMismatch("nu must have $(Nx * Ny) cell values."))
    nuv = vec(nu)
    T = eltype(nuv)
    out = zeros(T, Nx * (Ny + 1))
    for j in 0:Ny, i in 1:Nx
        im = _wrap(i - 1, Nx)
        rows = j == 0 ? (1,) : j == Ny ? (Ny,) : (j, j + 1)
        s = zero(T)
        for jj in rows
            s += nuv[_cell(im, jj, Nx)] + nuv[_cell(i, jj, Nx)]
        end
        out[_corner(i, j, Nx)] = s / (2 * length(rows))
    end
    return out
end

"""
    build_open_channel_viscous_operator(ops, nu) -> L

Homogeneous viscous operator `L(nu)`, an approximation of
`div(2 nu sym(grad u))`, with `M L = -(X' diag(2 W nu) X + Y' diag(2 W nu) Y +
S' diag(w nu_q) S)`. `nu` must be finite and strictly positive.
"""
function build_open_channel_viscous_operator(ops::OpenChannelMACOperators, nu::AbstractArray)
    length(nu) == length(ops.cell_volume) || throw(DimensionMismatch(
        "nu must have $(length(ops.cell_volume)) cell values."
    ))
    all(x -> isfinite(x) && x > 0, nu) || throw(ArgumentError(
        "The viscous operator requires finite, strictly positive viscosities."
    ))
    nuv = vec(nu)
    nu_q = open_channel_corner_viscosity(ops, nuv)
    normal = spdiagm(0 => 2 .* ops.cell_volume .* nuv)
    shear = spdiagm(0 => ops.corner_weight .* nu_q)
    gram = transpose(ops.X) * normal * ops.X +
           transpose(ops.Y) * normal * ops.Y +
           transpose(ops.S) * shear * ops.S
    return -(spdiagm(0 => inv.(ops.velocity_mass)) * gram)
end

# ==============================================================================
# OPEN-BOUNDARY LOAD
# ==============================================================================

"""
    top_boundary_extrapolation(ops, z) -> Vector

Linear extrapolation `EX(z)` of a cell array to `Gamma` in every column,
`z[i, Ny] + (z[i, Ny] - z[i, Ny - 1]) * d / dy_f[Ny]` with `d` the distance
from the top centres to `Gamma`; on a uniform grid `(3 z_N - z_{N-1})/2`.
"""
function top_boundary_extrapolation(ops::OpenChannelMACOperators, z::AbstractArray)
    g = ops.geometry
    Nx, Ny = g.Nx, g.Ny
    length(z) == Nx * Ny || throw(DimensionMismatch("z must have $(Nx * Ny) cell values."))
    zv = vec(z)
    ratio = _outlet_half(g) / g.dy_f[Ny]
    return [zv[_cell(i, Ny, Nx)] + (zv[_cell(i, Ny, Nx)] - zv[_cell(i, Ny - 1, Nx)]) * ratio for i in 1:Nx]
end

raw"""
    open_channel_outlet_traction_load(ops, nu, G, p_gamma) -> Vector

Explicit acceleration of the outlet rows `V[i, Ny + 1]` due to the
open-boundary data,

(E_\Gamma)_i = \frac{2\,\mathrm{EX}(\nu G)_i - p_{\Gamma,i}}{d},

with `d` the half distance between the top centres and `Gamma` (`h/2` on a
uniform grid, giving `(4 EX(nu G) - 2 p_Gamma)/h`). The normal viscous
traction `2 nu d_y v = 2 nu G` is extrapolated as the product `nu G`, and the
pressure datum `p_gamma` (one value per column) is lifted out of the
homogeneous gradient `H`. These loads belong to the explicit acceleration
only; `L` and `H` carry no affine part.
"""
function open_channel_outlet_traction_load(
    ops::OpenChannelMACOperators,
    nu::AbstractArray,
    G::AbstractArray,
    p_gamma::AbstractVector,
)
    g = ops.geometry
    length(nu) == length(G) == g.Nx * g.Ny || throw(DimensionMismatch(
        "nu and G must have $(g.Nx * g.Ny) cell values."
    ))
    length(p_gamma) == g.Nx || throw(DimensionMismatch("p_gamma must have $(g.Nx) values."))
    traction = top_boundary_extrapolation(ops, vec(nu) .* vec(G))
    return (2 .* traction .- p_gamma) ./ _outlet_half(g)
end

# ==============================================================================
# SADDLE-POINT MATRIX
# ==============================================================================

raw"""
    build_open_channel_saddle_matrix(ops, L, b, gamma)

Sparse matrix of the constrained velocity system

\begin{pmatrix} I - bL & \gamma H \\ D & 0 \end{pmatrix}
\begin{pmatrix} u \\ p \end{pmatrix}
= \begin{pmatrix} r \\ g \end{pmatrix}.

For `b >= 0`, `gamma > 0` and `M L` symmetric negative semidefinite it is
nonsingular for every `b`; `b = 0` gives the `M`-orthogonal projection onto
`D u = g`.
"""
function build_open_channel_saddle_matrix(ops::OpenChannelMACOperators, L::AbstractMatrix, b::Real, gamma::Real)
    (isfinite(b) && b >= 0) || throw(ArgumentError("b must be finite and non-negative."))
    (isfinite(gamma) && gamma > 0) || throw(ArgumentError("gamma must be finite and strictly positive."))
    nu = size(ops.D, 2)
    nc = size(ops.D, 1)
    size(L) == (nu, nu) || throw(DimensionMismatch("L must be $(nu) x $(nu)."))
    T = promote_type(eltype(L), typeof(b), typeof(gamma), eltype(ops.H))
    A = sparse(one(T) * I, nu, nu) - b * sparse(L)
    return [A  gamma * ops.H; ops.D  spzeros(T, nc, nc)]
end

end # module OpenChannelOperators

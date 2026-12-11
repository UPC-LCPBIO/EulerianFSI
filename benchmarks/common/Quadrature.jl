# Gauss-Legendre quadrature for cell and face averages of continuous fields.

export gauss_legendre, interval_average, cell_average, cell_averages

"""
    gauss_legendre(n) -> (nodes, weights)

Gauss-Legendre rule with `n` points on `[-1, 1]`, from the eigenvalues of the
Jacobi matrix (Golub-Welsch). Exact for polynomials of degree `2n - 1`.
"""
function gauss_legendre(n::Integer)
    n >= 1 || throw(ArgumentError("The quadrature needs at least one point."))
    n == 1 && return [0.0], [2.0]
    beta = [k / sqrt(4k^2 - 1) for k in 1:(n - 1)]
    E = eigen(SymTridiagonal(zeros(n), beta))
    nodes = E.values
    weights = 2 .* E.vectors[1, :] .^ 2
    return nodes, weights
end

# Rules already computed, by number of points. `gauss_legendre` is
# deterministic, so a stored rule is the rule a new computation would return;
# the averages below only read it.
const _GAUSS_LEGENDRE_RULES = Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}()
const _GAUSS_LEGENDRE_LOCK = ReentrantLock()

_stored_gauss_legendre(n::Integer) =
    lock(() -> get!(() -> gauss_legendre(n), _GAUSS_LEGENDRE_RULES, Int(n)), _GAUSS_LEGENDRE_LOCK)

"""Average of `f(x)` over `[a, b]` with an `n`-point Gauss rule, normalized as in `cell_average`."""
function interval_average(f, a::Real, b::Real, n::Integer=8)
    x, w = _stored_gauss_legendre(n)
    mid, half = (a + b) / 2, (b - a) / 2
    return sum(w[k] * f(mid + half * x[k]) for k in eachindex(x)) / sum(w)
end

"""
Average of `f(x, y)` over `[x0, x1] x [y0, y1]` with an `n x n` Gauss rule.

The weighted sum is divided by the floating-point sum of the same weights,
accumulated in the same order. Rounded multiplication, addition and division
are monotone and `0 w` and `1 w` are exact, so the average of values in
`[0, 1]` lies in `[0, 1]` exactly and the constants 0 and 1 are reproduced
exactly; this keeps the cell averages of an indicator admissible without any
clipping. Other constants are reproduced up to rounding.
"""
function cell_average(f, x0::Real, x1::Real, y0::Real, y1::Real, n::Integer=8)
    x, w = _stored_gauss_legendre(n)
    mx, hx = (x0 + x1) / 2, (x1 - x0) / 2
    my, hy = (y0 + y1) / 2, (y1 - y0) / 2
    total = 0.0
    weight = 0.0
    for a in eachindex(x), b in eachindex(x)
        wab = w[a] * w[b]
        total += wab * f(mx + hx * x[a], my + hy * x[b])
        weight += wab
    end
    return total / weight
end

"""
    cell_averages(f, grid; n=8, subdivisions=1, threaded=false) -> Matrix

Cell averages of `f(x, y)` on the cells of `grid` (`x_u`, `y_v` are the cell
edges). Each cell is split into `subdivisions^2` subcells, each integrated with
an `n x n` Gauss rule, for integrands with reduced smoothness. With
`threaded = true` the rows of cells are distributed over the Julia threads of
the session; every cell is computed as in the serial loop, so the result does
not depend on the number of threads, and `f` must be free of shared mutable
state.
"""
function cell_averages(f, grid; n::Integer=8, subdivisions::Integer=1, threaded::Bool=false)
    A = zeros(Float64, grid.Nx, grid.Ny)
    if threaded
        Threads.@threads for j in 1:grid.Ny
            _cell_averages_row!(A, f, grid, j, n, subdivisions)
        end
    else
        for j in 1:grid.Ny
            _cell_averages_row!(A, f, grid, j, n, subdivisions)
        end
    end
    return A
end

function _cell_averages_row!(A, f, grid, j, n, subdivisions)
    Nx = grid.Nx
    m = subdivisions
    for i in 1:Nx
        x0, x1 = grid.x_u[i], grid.x_u[i + 1]
        y0, y1 = grid.y_v[j], grid.y_v[j + 1]
        total = 0.0
        for a in 1:m, b in 1:m
            xa, xb = x0 + (a - 1) * (x1 - x0) / m, x0 + a * (x1 - x0) / m
            ya, yb = y0 + (b - 1) * (y1 - y0) / m, y0 + b * (y1 - y0) / m
            total += cell_average(f, xa, xb, ya, yb, n)
        end
        A[i, j] = total / m^2
    end
    return A
end

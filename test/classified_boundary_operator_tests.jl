using Test
using LinearAlgebra
using SparseArrays
using EulerianFSI
using EulerianFSI.OpenChannelOperators
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.Operators: divergence, velocity_gradient, symmetric_stress_divergence
using EulerianFSI.MomentumTransport: conservative_convection
using EulerianFSI.ResourceTransport: assemble_resource_mass_operator

# Face-classified MAC operators. Exact identities are checked in rational
# arithmetic on non-uniform grids; consistency is measured on uniform grids
# against smooth fields; on the x-periodic channel the operators are compared
# with OpenChannelOperators and the channel resource assembly bitwise.

const _CB = EulerianFSI.ClassifiedBoundaryOperators
const _CQ = Rational{BigInt}

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

"""Centre distances of a cell-centred axis with the given cell widths."""
function _cb_axis(widths::AbstractVector, periodic::Bool)
    n = length(widths)
    f = similar(widths, n + 1)
    for i in 2:n
        f[i] = (widths[i - 1] + widths[i]) / 2
    end
    f[1] = periodic ? (widths[n] + widths[1]) / 2 : widths[1]
    f[n + 1] = periodic ? f[1] : widths[n]
    return f
end

_cb_widths(n, seed) = [_CQ(5 + mod(seed * k + 2, 4), 8 * n) for k in 1:n]

function _cb_geometry(Nx, Ny; periodic_x=false, periodic_y=false, h=nothing, classes...)
    dx = h === nothing ? _cb_widths(Nx, 3) : fill(_CQ(h), Nx)
    dy = h === nothing ? _cb_widths(Ny, 5) : fill(_CQ(h), Ny)
    return ClassifiedMACGeometry(Nx, Ny, dx, dy, _cb_axis(dx, periodic_x), _cb_axis(dy, periodic_y);
                                 periodic_x=periodic_x, periodic_y=periodic_y, classes...)
end

# Configurations on 5 x 4 cells: every face class, aperture junctions, mixed
# sides, every kind of domain corner, open and closed domains.
const _CB_CONFIGURATIONS = [
    "strip" => (periodic_x=true, bottom=:wall, top=:pressure),
    "transposed strip" => (periodic_y=true, left=:wall, right=:pressure),
    "closed cavity" => NamedTuple(),
    "aperture cavity" => (bottom=[:wall, :pressure, :pressure, :wall, :wall],),
    "pressure channel" => (left=:pressure, right=:pressure),
    "inlet channel" => (left=:inlet, right=:pressure),
    "mixed" => (left=[:inlet, :inlet, :pressure, :pressure], right=[:pressure, :wall, :wall, :pressure],
                bottom=[:wall, :pressure, :wall, :inlet, :inlet], top=[:pressure, :pressure, :wall, :wall, :inlet]),
    "inlet box" => (left=:inlet, right=:inlet),
    "torus" => (periodic_x=true, periodic_y=true),
]
const _CB_CLOSED = ("closed cavity", "inlet box", "torus")

_cb_configuration(name; kwargs...) = _cb_geometry(5, 4; Dict(_CB_CONFIGURATIONS)[name]..., kwargs...)

"""Prescribed normal velocities: zero on walls, values of both signs on inlets."""
function _cb_prescribed(ops)
    g = ops.geometry
    b = zeros(_CQ, ops.nprescribed)
    for j in axes(ops.xprescribed, 2), i in axes(ops.xprescribed, 1)
        k = ops.xprescribed[i, j]
        (k > 0 && _CB._xface_class(g, i, j) === :inlet) && (b[k] = _CQ(3 - i - 2j, 7))
    end
    for j in axes(ops.yprescribed, 2), i in axes(ops.yprescribed, 1)
        k = ops.yprescribed[i, j]
        (k > 0 && _CB._yface_class(g, i, j) === :inlet) && (b[k] = _CQ(2i - j + 1, 9))
    end
    return b
end

"""Tangential traces: nonzero values, zero at the vertices of pressure faces."""
function _cb_traces(ops)
    g = ops.geometry
    tau = zeros(_CQ, last(ops.trace_ranges.right))
    sides = ((:bottom, g.bottom, g.Nx, g.periodic_x), (:top, g.top, g.Nx, g.periodic_x),
             (:left, g.left, g.Ny, g.periodic_y), (:right, g.right, g.Ny, g.periodic_y))
    for (s, (side, classes, n, periodic)) in enumerate(sides)
        for (k, index) in enumerate(getfield(ops.trace_ranges, side))
            open = any(classes[f] === :pressure for f in _CB._side_faces_at_vertex(n, periodic, k))
            tau[index] = open ? 0 : _CQ(k + 2s - 4 + (k + s == 5 ? 1 : 0), 3 + s)
        end
    end
    return tau
end

_cb_free(ops; seed=1) = [_CQ(mod(seed * 7k + 3, 11) - 5, 4 + mod(k, 3)) for k in 1:ops.nfree]
_cb_cells(g; seed=1) = [_CQ(mod(seed * (i + 3j) + 1, 9) - 4, 5) for i in 1:g.Nx, j in 1:g.Ny]
_cb_viscosity(g) = [1 + _CQ(mod(2i + 5j, 7), 6) for i in 1:g.Nx, j in 1:g.Ny]

function _cb_full(ops, u, b=zeros(eltype(u), ops.nprescribed))
    g = ops.geometry
    U = zeros(eltype(u), g.Nx + 1, g.Ny)
    V = zeros(eltype(u), g.Nx, g.Ny + 1)
    return classified_velocity_arrays!(U, V, ops, u, b)
end

"""Scatter values on the pressure faces into full face arrays."""
function _cb_pressure_full(ops, values)
    w = zeros(eltype(values), ops.nfree)
    w[ops.pressure_faces] .= values
    return _cb_full(ops, w)
end

"""Rank by exact Gaussian elimination."""
function _cb_rank(A::AbstractMatrix)
    M = Matrix{_CQ}(A)
    m, n = size(M)
    r = 0
    for c in 1:n
        r == m && break
        p = findfirst(i -> !iszero(M[i, c]), (r + 1):m)
        p === nothing && continue
        p += r
        M[[r + 1, p], :] = M[[p, r + 1], :]
        for i in (r + 2):m
            iszero(M[i, c]) || (M[i, :] .-= (M[i, c] / M[r + 1, c]) .* M[r + 1, :])
        end
        r += 1
    end
    return r
end

raw"""
Viscous acceleration `L u + l` of every free face from the flux form of the
rows,

  (2/a_f)(nu_K+ X_K+ - nu_K- X_K-) + (1/c_f)(nu_q+ S_q+ - nu_q- S_q-),

with `a_f` the dual width of the face (halved on a pressure face), `c_f` the
width of its cells along the face, the normal strain rates of the full arrays
(missing cells contribute zero) and the vertex shear rates written case by
case, a difference towards a bounded side using its trace at half distance.
"""
function _cb_reference_viscous(ops, nu, U, V, tau)
    g = ops.geometry
    Nx, Ny, px, py = g.Nx, g.Ny, g.periodic_x, g.periodic_y
    T = eltype(U)
    X = [(U[i + 1, j] - U[i, j]) / g.dx_c[i] for i in 1:Nx, j in 1:Ny]
    Y = [(V[i, j + 1] - V[i, j]) / g.dy_c[j] for i in 1:Nx, j in 1:Ny]
    trace(side, k) = tau[getfield(ops.trace_ranges, side)[k]]
    function shear(i, jv)
        dudy = if !py && jv == 1
            (U[i, 1] - trace(:bottom, i)) / (g.dy_f[1] / 2)
        elseif !py && jv == Ny + 1
            (trace(:top, i) - U[i, Ny]) / (g.dy_f[Ny + 1] / 2)
        else
            (U[i, mod1(jv, Ny)] - U[i, mod1(jv - 1, Ny)]) / g.dy_f[jv]
        end
        dvdx = if !px && i == 1
            (V[1, jv] - trace(:left, jv)) / (g.dx_f[1] / 2)
        elseif !px && i == Nx + 1
            (trace(:right, jv) - V[Nx, jv]) / (g.dx_f[Nx + 1] / 2)
        else
            (V[mod1(i, Nx), jv] - V[mod1(i - 1, Nx), jv]) / g.dx_f[i]
        end
        return dudy + dvdx
    end
    function nuq(i, jv)
        rows = (!py && jv == 1) ? [1] : (!py && jv == Ny + 1) ? [Ny] : [mod1(jv - 1, Ny), mod1(jv, Ny)]
        cols = (!px && i == 1) ? [1] : (!px && i == Nx + 1) ? [Nx] : [mod1(i - 1, Nx), mod1(i, Nx)]
        return sum(nu[a, c] for a in cols, c in rows) / (length(rows) * length(cols))
    end
    out = zeros(T, ops.nfree)
    for j in 1:Ny, i in 1:(px ? Nx : Nx + 1)
        k = ops.xfree[i, j]
        k > 0 || continue
        a = (!px && (i == 1 || i == Nx + 1)) ? g.dx_f[i] / 2 : g.dx_f[i]
        plus = (px || i <= Nx) ? nu[mod1(i, Nx), j] * X[mod1(i, Nx), j] : zero(T)
        minus = (px || i >= 2) ? nu[mod1(i - 1, Nx), j] * X[mod1(i - 1, Nx), j] : zero(T)
        up = py ? mod1(j + 1, Ny) : j + 1
        out[k] = 2 * (plus - minus) / a + (nuq(i, up) * shear(i, up) - nuq(i, j) * shear(i, j)) / g.dy_c[j]
    end
    for j in 1:(py ? Ny : Ny + 1), i in 1:Nx
        k = ops.yfree[i, j]
        k > 0 || continue
        a = (!py && (j == 1 || j == Ny + 1)) ? g.dy_f[j] / 2 : g.dy_f[j]
        plus = (py || j <= Ny) ? nu[i, mod1(j, Ny)] * Y[i, mod1(j, Ny)] : zero(T)
        minus = (py || j >= 2) ? nu[i, mod1(j - 1, Ny)] * Y[i, mod1(j - 1, Ny)] : zero(T)
        right = px ? mod1(i + 1, Nx) : i + 1
        out[k] = 2 * (plus - minus) / a + (nuq(right, j) * shear(right, j) - nuq(i, j) * shear(i, j)) / g.dx_c[i]
    end
    return out
end

# ------------------------------------------------------------------------------
# Symmetries of the rectangle: transposition and the two reflections
# ------------------------------------------------------------------------------

_cb_side(classes) = isempty(classes) ? nothing : classes

function _cb_image(g::ClassifiedMACGeometry, s::Symbol)
    if s === :transpose
        return ClassifiedMACGeometry(g.Ny, g.Nx, g.dy_c, g.dx_c, g.dy_f, g.dx_f;
            periodic_x=g.periodic_y, periodic_y=g.periodic_x,
            left=_cb_side(g.bottom), right=_cb_side(g.top), bottom=_cb_side(g.left), top=_cb_side(g.right))
    elseif s === :reflect_x
        return ClassifiedMACGeometry(g.Nx, g.Ny, reverse(g.dx_c), g.dy_c, reverse(g.dx_f), g.dy_f;
            periodic_x=g.periodic_x, periodic_y=g.periodic_y,
            left=_cb_side(g.right), right=_cb_side(g.left),
            bottom=_cb_side(reverse(g.bottom)), top=_cb_side(reverse(g.top)))
    else
        return ClassifiedMACGeometry(g.Nx, g.Ny, g.dx_c, reverse(g.dy_c), g.dx_f, reverse(g.dy_f);
            periodic_x=g.periodic_x, periodic_y=g.periodic_y,
            left=_cb_side(reverse(g.left)), right=_cb_side(reverse(g.right)),
            bottom=_cb_side(g.top), top=_cb_side(g.bottom))
    end
end

# Face arrays; `sign = -1` for the components of a vector, `+1` for scalars
# attached to faces.
function _cb_image_faces(U, V, s::Symbol, sign)
    s === :transpose && return permutedims(V), permutedims(U)
    Nx, Ny = size(V, 1), size(U, 2)
    s === :reflect_x && return [sign * U[Nx + 2 - i, j] for i in 1:(Nx + 1), j in 1:Ny],
                               [V[Nx + 1 - i, j] for i in 1:Nx, j in 1:(Ny + 1)]
    return [U[i, Ny + 1 - j] for i in 1:(Nx + 1), j in 1:Ny],
           [sign * V[i, Ny + 2 - j] for i in 1:Nx, j in 1:(Ny + 1)]
end

_cb_image_cells(z, s::Symbol) = s === :transpose ? permutedims(z) :
                                s === :reflect_x ? z[end:-1:1, :] : z[:, end:-1:1]

# Vertex index along a direction with n cells under reflection.
_cb_vertex_reflection(k, n, periodic) = periodic ? mod1(n + 2 - k, n) : n + 2 - k

function _cb_image_vertices(q::AbstractVector, ops, s::Symbol)
    g = ops.geometry
    Q = reshape(q, ops.nvx, ops.nvy)
    s === :transpose && return vec(permutedims(Q))
    if s === :reflect_x
        return vec([Q[_cb_vertex_reflection(i, g.Nx, g.periodic_x), j] for i in 1:ops.nvx, j in 1:ops.nvy])
    end
    return vec([Q[i, _cb_vertex_reflection(j, g.Ny, g.periodic_y)] for i in 1:ops.nvx, j in 1:ops.nvy])
end

function _cb_image_traces(tau, ops, opsB, s::Symbol)
    g = ops.geometry
    side(name) = tau[getfield(ops.trace_ranges, name)]
    reflect(v, n, periodic) = [v[_cb_vertex_reflection(k, n, periodic)] for k in eachindex(v)]
    if s === :transpose
        sides = (bottom=side(:left), top=side(:right), left=side(:bottom), right=side(:top))
    elseif s === :reflect_x
        sides = (bottom=-reflect(side(:bottom), g.Nx, g.periodic_x), top=-reflect(side(:top), g.Nx, g.periodic_x),
                 left=side(:right), right=side(:left))
    else
        sides = (bottom=side(:top), top=side(:bottom),
                 left=-reflect(side(:left), g.Ny, g.periodic_y), right=-reflect(side(:right), g.Ny, g.periodic_y))
    end
    out = zeros(eltype(tau), length(tau))
    for name in (:bottom, :top, :left, :right)
        out[getfield(opsB.trace_ranges, name)] .= getfield(sides, name)
    end
    return out
end

function _cb_image_side_data(data::NamedTuple, s::Symbol)
    get_side(name) = haskey(data, name) ? getfield(data, name) : nothing
    pairs = if s === :transpose
        (:left => get_side(:bottom), :right => get_side(:top), :bottom => get_side(:left), :top => get_side(:right))
    elseif s === :reflect_x
        (:left => get_side(:right), :right => get_side(:left),
         :bottom => (get_side(:bottom) === nothing ? nothing : reverse(get_side(:bottom))),
         :top => (get_side(:top) === nothing ? nothing : reverse(get_side(:top))))
    else
        (:left => (get_side(:left) === nothing ? nothing : reverse(get_side(:left))),
         :right => (get_side(:right) === nothing ? nothing : reverse(get_side(:right))),
         :bottom => get_side(:top), :top => get_side(:bottom))
    end
    kept = [p for p in pairs if p.second !== nothing]
    return NamedTuple{Tuple(first.(kept))}(Tuple(last.(kept)))
end

# A sequence of symmetries, applied from the first to the last: a transposition
# followed by a reflection is a quarter turn, the two reflections together a
# half turn.
_cb_image(g::ClassifiedMACGeometry, seq::Tuple) = foldl(_cb_image, seq; init=g)
_cb_image_faces(U, V, seq::Tuple, sign) = foldl((UV, s) -> _cb_image_faces(UV..., s, sign), seq; init=(U, V))
_cb_image_cells(z, seq::Tuple) = foldl(_cb_image_cells, seq; init=z)
_cb_image_side_data(data::NamedTuple, seq::Tuple) = foldl(_cb_image_side_data, seq; init=data)
function _cb_image_vertices(q::AbstractVector, ops, seq::Tuple)
    for s in seq
        q = _cb_image_vertices(q, ops, s)
        ops = build_classified_operators(_cb_image(ops.geometry, s))
    end
    return q
end
function _cb_image_traces(tau, ops, opsB, seq::Tuple)
    for s in seq
        next = build_classified_operators(_cb_image(ops.geometry, s))
        tau = _cb_image_traces(tau, ops, next, s)
        ops = next
    end
    return tau
end

"""Resource data of a configuration: inflow on every side with inlet or pressure faces, Dirichlet on some."""
function _cb_resource_data(g::ClassifiedMACGeometry)
    inflow = Pair{Symbol,Vector{_CQ}}[]
    dirichlet = Pair{Symbol,Vector{_CQ}}[]
    for (k, side) in enumerate((:left, :right, :bottom, :top))
        classes = getproperty(g, side)
        isempty(classes) && continue
        n = length(classes)
        any(!=(:wall), classes) && push!(inflow, side => [_CQ(k + f, 4 + k) for f in 1:n])
        isodd(k + n) && push!(dirichlet, side => [_CQ(2k + f, 7) for f in 1:n])
    end
    return NamedTuple(inflow), NamedTuple(dirichlet)
end

# ------------------------------------------------------------------------------
# Construction and validation
# ------------------------------------------------------------------------------

@testset "Classified operators: classes, layout and validation" begin
    g = _cb_configuration("mixed")
    ops = build_classified_operators(g)
    # Free faces: interior faces and pressure faces; prescribed: walls and inlets.
    nx_pressure = count(==(:pressure), g.left) + count(==(:pressure), g.right)
    ny_pressure = count(==(:pressure), g.bottom) + count(==(:pressure), g.top)
    @test ops.nfree == 4 * 4 + 5 * 3 + nx_pressure + ny_pressure
    @test ops.nprescribed == 2 * 4 + 2 * 5 - nx_pressure - ny_pressure
    @test length(ops.pressure_faces) == nx_pressure + ny_pressure
    @test issorted(ops.pressure_faces)
    # x-faces first (i fastest), then y-faces.
    @test ops.xfree[2, 1] == 1 + (g.left[1] === :pressure)
    @test maximum(ops.xfree) < minimum(filter(>(0), ops.yfree))
    # Gather and scatter are inverse to each other.
    u, b = _cb_free(ops), _cb_prescribed(ops)
    U, V = _cb_full(ops, u, b)
    @test classified_velocity_vector(ops, U, V) == u
    @test classified_prescribed_velocity(ops, U, V) == b
    # Periodic duplicates are written.
    s = build_classified_operators(_cb_configuration("torus"))
    Us, Vs = _cb_full(s, _cb_free(s))
    @test Us[end, :] == Us[1, :] && Vs[:, end] == Vs[:, 1]

    # Invalid classes and data.
    @test_throws ArgumentError _cb_geometry(5, 4; left=:open)
    @test_throws ArgumentError _cb_geometry(5, 4; periodic_x=true, left=:wall)
    @test_throws DimensionMismatch _cb_geometry(5, 4; bottom=[:wall, :pressure])
    @test_throws ArgumentError _cb_geometry(1, 4)
    @test_throws ArgumentError ClassifiedMACGeometry(3, 3, fill(_CQ(1, 3), 3), fill(_CQ(1, 3), 3),
        [_CQ(1, 3), _CQ(1, 3), _CQ(1, 3), _CQ(1, 4)], _cb_axis(fill(_CQ(1, 3), 3), false); periodic_x=true, periodic_y=false)
    nu = _cb_viscosity(g)
    tau = _cb_traces(ops)
    wall_motion = copy(b)
    k = ops.yprescribed[1, 1]                                  # bottom wall face
    @test g.bottom[1] === :wall
    wall_motion[k] = 1
    @test_throws ArgumentError classified_viscous_affine_load(ops, nu, wall_motion, tau)
    # The tangential velocity vanishes at the vertices of a pressure face:
    # the bottom vertices 2 and 3 bound the pressure face V[2, 1].
    bad = copy(tau)
    bad[ops.trace_ranges.bottom[3]] = 1
    @test_throws ArgumentError classified_viscous_affine_load(ops, nu, b, bad)
    @test_throws ArgumentError classified_tangential_traces(ops; bottom=1)
    @test classified_tangential_traces(ops; bottom=[1, 0, 0, 1, 1, 1]) ==
          vcat(_CQ[1, 0, 0, 1, 1, 1], zeros(_CQ, length(tau) - 6))
    @test_throws ArgumentError classified_tangential_traces(s; bottom=1)
    # Resource data: the inflow value is required where inflow can occur.
    U0, V0 = _cb_full(ops, zero(u), b)
    D0 = ones(_CQ, 5, 4)
    @test_throws ArgumentError assemble_classified_resource_operator(ops, U0, V0, D0, zeros(_CQ, 5, 4))
    @test_throws ArgumentError assemble_classified_resource_operator(ops, U0, V0, D0, zeros(_CQ, 5, 4);
        inflow=(left=ones(_CQ, 4), right=ones(_CQ, 4), bottom=ones(_CQ, 5), top=ones(_CQ, 5), front=ones(_CQ, 5)))
    # The saddle builders refuse the wrong kind of domain.
    closed = build_classified_operators(_cb_configuration("closed cavity"))
    Lc = build_classified_viscous_operator(closed, _cb_viscosity(closed.geometry))
    @test_throws ArgumentError build_classified_saddle_matrix(closed, Lc, 1, 1)
    @test_throws ArgumentError build_classified_gauged_saddle_matrix(ops, build_classified_viscous_operator(ops, nu), 1, 1)
end

# ------------------------------------------------------------------------------
# Exact identities
# ------------------------------------------------------------------------------

@testset "Classified operators: exact adjointness, divergence theorem, rank and pressure kernel" begin
    for (name, _) in _CB_CONFIGURATIONS
        g = _cb_configuration(name)
        ops = build_classified_operators(g)
        nc = g.Nx * g.Ny
        D, H = Matrix(ops.D), Matrix(ops.H)
        M, W = Diagonal(ops.velocity_mass), Diagonal(ops.cell_volume)
        @test M * H == -transpose(D) * W
        # Discrete divergence theorem with the realized divergence D u + D_P b.
        u, b = _cb_free(ops), _cb_prescribed(ops)
        U, V = _cb_full(ops, u, b)
        realized = D * u .+ Matrix(ops.D_prescribed) * b
        @test sum(ops.cell_volume .* realized) == classified_boundary_velocity_flux(ops, U, V).total
        # The realized divergence is the divergence of the full arrays.
        gu = _cb_configuration(name; h=1//4)
        opsu = build_classified_operators(gu)
        Uu, Vu = _cb_full(opsu, _cb_free(opsu), _cb_prescribed(opsu))
        metrics = build_mesh_metrics(generate_grid(1.25, 1.0, 5, 4; stretch_x=:uniform, stretch_y=:uniform);
                                     periodic_x=gu.periodic_x, periodic_y=gu.periodic_y)
        @test vec(divergence(Float64.(Uu), Float64.(Vu), metrics)) ≈
              Float64.(opsu.D * _cb_free(opsu) .+ opsu.D_prescribed * _cb_prescribed(opsu)) atol=1e-13
        closed = name in _CB_CLOSED
        @test (name in _CB_CLOSED) == isempty(ops.pressure_faces)
        # Rank of D, kernel of H and invertibility of D H.
        @test _cb_rank(D) == nc - closed
        @test iszero(H * ones(_CQ, nc)) == closed
        @test _cb_rank(D * H) == nc - closed
        closed && @test iszero(D * H * ones(_CQ, nc))
        # Constants are W-orthogonal to the range of D exactly when closed.
        @test iszero(transpose(W * ones(_CQ, nc)) * D) == closed
    end
end

@testset "Classified operators: exact viscous Gram identities and the affine work" begin
    for (name, _) in _CB_CONFIGURATIONS
        g = _cb_configuration(name)
        ops = build_classified_operators(g)
        nu = _cb_viscosity(g)
        L = Matrix(build_classified_viscous_operator(ops, nu))
        nuq = classified_corner_viscosity(ops, nu)
        N = Diagonal(2 .* ops.cell_volume .* vec(nu))
        Q = Diagonal(ops.corner_weight .* nuq)
        X, Y, S = Matrix(ops.X), Matrix(ops.Y), Matrix(ops.S)
        gram = X' * N * X + Y' * N * Y + S' * Q * S
        M = Diagonal(ops.velocity_mass)
        @test M * L == -gram
        @test M * L == transpose(M * L)
        u, b, tau = _cb_free(ops), _cb_prescribed(ops), _cb_traces(ops)
        @test u' * M * L * u == -(sum(N.diag .* (X * u) .^ 2) + sum(N.diag .* (Y * u) .^ 2) + sum(Q.diag .* (S * u) .^ 2))
        # Affine part: zero for zero data, and the work identity
        # u' M (L u + l) = -e' Omega e + a' Omega e with the full strain rates e
        # and their affine part a.
        l = classified_viscous_affine_load(ops, nu, b, tau)
        @test iszero(classified_viscous_affine_load(ops, nu, zero(b), zero(tau)))
        ex, ey, es = classified_strain_rates(ops, u, b, tau)
        ax, ay, as = classified_strain_rates(ops, zero(u), b, tau)
        dissipation = sum(N.diag .* (ex .^ 2 .+ ey .^ 2)) + sum(Q.diag .* es .^ 2)
        boundary_power = sum(N.diag .* (ax .* ex .+ ay .* ey)) + sum(Q.diag .* as .* es)
        @test u' * M * (L * u .+ l) == -dissipation + boundary_power
        # Vertex control areas and cell volumes tile the rectangle; for the
        # velocity control volumes see the next testset.
        area = sum(g.dx_c) * sum(g.dy_c)
        @test sum(ops.corner_weight) == area
        @test sum(ops.cell_volume) == area
    end
end

@testset "Classified operators: velocity control volumes and the masses of the free unknowns" begin
    # Every geometric x-face (each periodic seam once) has the control volume
    # dx_f dy_c, halved on a bounded side, and these volumes tile the
    # rectangle; likewise in y. The velocity mass of a free unknown is the
    # control volume of its face, so the masses of the free unknowns sum to
    # twice the area minus the control volumes of the prescribed faces: they
    # tile the rectangle in each direction only when no face is prescribed.
    for (name, _) in _CB_CONFIGURATIONS
        g = _cb_configuration(name)
        ops = build_classified_operators(g)
        area = sum(g.dx_c) * sum(g.dy_c)
        xvolume(i, j) = (!g.periodic_x && (i == 1 || i == g.Nx + 1) ? g.dx_f[i] / 2 : g.dx_f[i]) * g.dy_c[j]
        yvolume(i, j) = g.dx_c[i] * (!g.periodic_y && (j == 1 || j == g.Ny + 1) ? g.dy_f[j] / 2 : g.dy_f[j])
        xfaces = [(i, j) for i in 1:(g.periodic_x ? g.Nx : g.Nx + 1) for j in 1:g.Ny]
        yfaces = [(i, j) for i in 1:g.Nx for j in 1:(g.periodic_y ? g.Ny : g.Ny + 1)]
        @test sum(xvolume(f...) for f in xfaces) == area
        @test sum(yvolume(f...) for f in yfaces) == area
        free_x = [f for f in xfaces if ops.xfree[f...] > 0]
        free_y = [f for f in yfaces if ops.yfree[f...] > 0]
        @test length(free_x) + length(free_y) == ops.nfree
        @test all(ops.velocity_mass[ops.xfree[f...]] == xvolume(f...) for f in free_x)
        @test all(ops.velocity_mass[ops.yfree[f...]] == yvolume(f...) for f in free_y)
        prescribed_x = sum((xvolume(f...) for f in xfaces if ops.xfree[f...] == 0); init=zero(_CQ))
        prescribed_y = sum((yvolume(f...) for f in yfaces if ops.yfree[f...] == 0); init=zero(_CQ))
        @test sum(ops.velocity_mass[ops.xfree[f...]] for f in free_x) == area - prescribed_x
        @test sum(ops.velocity_mass[ops.yfree[f...]] for f in free_y) == area - prescribed_y
        @test sum(ops.velocity_mass) == 2 * area - prescribed_x - prescribed_y
        # Only the torus has no prescribed face.
        @test iszero(prescribed_x + prescribed_y) == (name == "torus")
    end
end

@testset "Classified operators: boundary rows against the flux form of every row type" begin
    # Every free face of every configuration, on non-uniform grids, with
    # variable viscosity, prescribed inlet velocities and moving walls.
    for (name, _) in _CB_CONFIGURATIONS
        g = _cb_configuration(name)
        ops = build_classified_operators(g)
        nu = _cb_viscosity(g)
        L = build_classified_viscous_operator(ops, nu)
        for seed in 1:2
            u, b, tau = _cb_free(ops; seed=seed), _cb_prescribed(ops), _cb_traces(ops)
            U, V = _cb_full(ops, u, b)
            @test L * u .+ classified_viscous_affine_load(ops, nu, b, tau) == _cb_reference_viscous(ops, nu, U, V, tau)
        end
    end

    # Explicit rows on the uniform 5 x 4 grid of the mixed configuration
    # (h = 1/4, nu = 1): the stencils written out by row type.
    h = _CQ(1, 4)
    g = _cb_configuration("mixed"; h=h)
    ops = build_classified_operators(g)
    nu = ones(_CQ, 5, 4)
    L = build_classified_viscous_operator(ops, nu)
    u, b, tau = _cb_free(ops), _cb_prescribed(ops), _cb_traces(ops)
    U, V = _cb_full(ops, u, b)
    a = L * u .+ classified_viscous_affine_load(ops, nu, b, tau)
    row(i, j, x) = a[x ? ops.xfree[i, j] : ops.yfree[i, j]]
    t(side, k) = tau[getfield(ops.trace_ranges, side)[k]]
    # Interior x-face U[3, 2].
    @test row(3, 2, true) == (2 * (U[4, 2] - 2U[3, 2] + U[2, 2]) + (U[3, 3] - 2U[3, 2] + U[3, 1]) +
                              (V[3, 3] - V[2, 3] - V[3, 2] + V[2, 2])) / h^2
    # Tangential row next to the bottom wall, U[4, 1]; the wall face V[3, 1] and
    # the inlet face V[4, 1] carry their prescribed normal velocities.
    @test row(4, 1, true) == (2 * (U[5, 1] - 2U[4, 1] + U[3, 1]) + (U[4, 2] - 3U[4, 1] + 2t(:bottom, 4)) +
                              (V[4, 2] - V[3, 2] - V[4, 1] + V[3, 1])) / h^2
    # Tangential row under the moving top wall, U[4, 4].
    @test row(4, 4, true) == (2 * (U[5, 4] - 2U[4, 4] + U[3, 4]) + (2t(:top, 4) - 3U[4, 4] + U[4, 3]) +
                              (V[4, 5] - V[3, 5] - V[4, 4] + V[3, 4])) / h^2
    # Normal row of the left pressure face U[1, 3] between two left-side vertices:
    # half cell in x (4 X / h), zero tangential velocity on the side.
    @test g.left[3] === :pressure && g.left[4] === :pressure
    @test row(1, 3, true) == (4 * (U[2, 3] - U[1, 3]) + (U[1, 4] - 2U[1, 3] + U[1, 2]) + 2 * (V[1, 4] - V[1, 3])) / h^2
    # Normal row of the right pressure face U[6, 1] at the inlet/open corner
    # (bottom-right; the bottom face V[5, 1] is an inlet): the corner vertex has
    # the half-distance differences of both sides, the quarter control area and
    # the viscosity of one cell.
    @test g.right[1] === :pressure && g.bottom[5] === :inlet
    corner = (U[6, 1] - t(:bottom, 6)) / (h / 2) + (t(:right, 1) - V[5, 1]) / (h / 2)
    side = (U[6, 2] - U[6, 1]) / h + (t(:right, 2) - V[5, 2]) / (h / 2)
    @test row(6, 1, true) == -4 * (U[6, 1] - U[5, 1]) / h^2 + (side - corner) / h
    # Normal row of the top-left pressure face V[1, 5] at the open/open corner.
    @test g.top[1] === :pressure && g.left[4] === :pressure
    corner = (t(:top, 1) - U[1, 4]) / (h / 2) + (V[1, 5] - t(:left, 5)) / (h / 2)
    right_vertex = (t(:top, 2) - U[2, 4]) / (h / 2) + (V[2, 5] - V[1, 5]) / h
    @test a[ops.yfree[1, 5]] == -4 * (V[1, 5] - V[1, 4]) / h^2 + (right_vertex - corner) / h
    # Aperture junction on the bottom side: the pressure face V[2, 1] next to the
    # wall face V[1, 1]; its left vertex is a class transition along a straight
    # side (half control area, two cells), not a domain corner.
    @test g.bottom[1] === :wall && g.bottom[2] === :pressure
    junction = (U[2, 1] - t(:bottom, 2)) / (h / 2) + (V[2, 1] - V[1, 1]) / h
    next = (U[3, 1] - t(:bottom, 3)) / (h / 2) + (V[3, 1] - V[2, 1]) / h
    @test t(:bottom, 2) == 0 && t(:bottom, 3) == 0
    @test a[ops.yfree[2, 1]] == 4 * (V[2, 2] - V[2, 1]) / h^2 + (next - junction) / h
    @test ops.corner_weight[2] == h^2 / 2 && ops.corner_weight[1] == h^2 / 4
    # Tangential row next to the left inlet, V[1, 2]: the inlet normal
    # velocities U[1, 1], U[1, 2] = b and the inlet tangential trace enter the
    # half-distance shear of the side vertex.
    @test g.left[1] === :inlet && g.left[2] === :inlet
    @test a[ops.yfree[1, 2]] == (2 * (V[1, 3] - 2V[1, 2] + V[1, 1]) + (V[2, 2] - 3V[1, 2] + 2t(:left, 2)) +
                                 (U[2, 2] - U[2, 1] - U[1, 2] + U[1, 1])) / h^2
end

@testset "Classified operators: open/wall domain corners" begin
    # The pressure channel on the uniform 5 x 4 grid (h = 1/4, nu = 1): pressure
    # faces on the left and right sides, moving walls at the bottom and top. The
    # normal row of an open face at a domain corner carries the half-distance
    # wall stencil of the velocity tangential to the wall, with the wall velocity
    # at the corner; the trace of the open side vanishes at the corner.
    h = _CQ(1, 4)
    g = _cb_configuration("pressure channel"; h=h)
    ops = build_classified_operators(g)
    nu = ones(_CQ, 5, 4)
    u, b, tau = _cb_free(ops), _cb_prescribed(ops), _cb_traces(ops)
    U, V = _cb_full(ops, u, b)
    a = build_classified_viscous_operator(ops, nu) * u .+ classified_viscous_affine_load(ops, nu, b, tau)
    t(side, k) = tau[getfield(ops.trace_ranges, side)[k]]
    @test g.left[1] === :pressure && g.bottom[1] === :wall && g.right[4] === :pressure && g.top[5] === :wall
    @test t(:bottom, 1) != 0 && t(:top, 6) != 0 && t(:left, 1) == 0 && t(:right, 5) == 0
    @test V[1, 1] == 0 && V[5, 5] == 0
    # Bottom-left corner: the left pressure face U[1, 1].
    @test a[ops.xfree[1, 1]] == (4 * (U[2, 1] - U[1, 1]) + (U[1, 2] - 3U[1, 1] + 2t(:bottom, 1)) +
                                 2 * (V[1, 2] - V[1, 1])) / h^2
    # Top-right corner: the right pressure face U[6, 4].
    @test a[ops.xfree[6, 4]] == (-4 * (U[6, 4] - U[5, 4]) + (2t(:top, 6) - 3U[6, 4] + U[6, 3]) +
                                 2 * (V[5, 4] - V[5, 5])) / h^2
    # Corner vertices have a quarter control area, side vertices a half.
    nvx = g.Nx + 1
    @test ops.corner_weight[1] == h^2 / 4 && ops.corner_weight[nvx * (g.Ny + 1)] == h^2 / 4
    @test ops.corner_weight[1 + nvx] == h^2 / 2
end

# ------------------------------------------------------------------------------
# Symmetries
# ------------------------------------------------------------------------------

@testset "Classified operators: rotation and reflection equivalence" begin
    # Every symmetry of the square other than the identity: the reflections in
    # x, in y and in the diagonal (transposition), the quarter turns in both
    # senses, the half turn and the reflection in the antidiagonal.
    symmetries = (:transpose, :reflect_x, :reflect_y, (:transpose, :reflect_x), (:transpose, :reflect_y),
                  (:reflect_x, :reflect_y), (:transpose, :reflect_x, :reflect_y))
    for (name, _) in _CB_CONFIGURATIONS, s in symmetries
        g = _cb_configuration(name)
        ops = build_classified_operators(g)
        gB = _cb_image(g, s)
        opsB = build_classified_operators(gB)
        nu, z, p = _cb_viscosity(g), _cb_cells(g), _cb_cells(g; seed=2)
        u, b, tau = _cb_free(ops), _cb_prescribed(ops), _cb_traces(ops)
        U, V = _cb_full(ops, u, b)
        UB, VB = _cb_image_faces(U, V, s, -1)
        uB, bB = classified_velocity_vector(opsB, UB, VB), classified_prescribed_velocity(opsB, UB, VB)
        tauB = _cb_image_traces(tau, ops, opsB, s)
        nuB, zB, pB = _cb_image_cells(nu, s), _cb_image_cells(z, s), _cb_image_cells(p, s)
        image_vector(w) = _cb_image_faces(_cb_full(ops, w)..., s, -1)
        image_scalar(w) = _cb_image_faces(_cb_full(ops, w)..., s, 1)
        full_B(w) = _cb_full(opsB, w)
        # Velocity masses and cell volumes; vertex areas and viscosities.
        @test image_scalar(ops.velocity_mass) == full_B(opsB.velocity_mass)
        @test _cb_image_cells(reshape(ops.cell_volume, g.Nx, g.Ny), s) == reshape(opsB.cell_volume, gB.Nx, gB.Ny)
        @test _cb_image_vertices(ops.corner_weight, ops, s) == opsB.corner_weight
        @test _cb_image_vertices(classified_corner_viscosity(ops, nu), ops, s) == classified_corner_viscosity(opsB, nuB)
        # Divergence, pressure gradient and the viscous acceleration with data.
        div_A = reshape(ops.D * u .+ ops.D_prescribed * b, g.Nx, g.Ny)
        @test _cb_image_cells(div_A, s) == reshape(opsB.D * uB .+ opsB.D_prescribed * bB, gB.Nx, gB.Ny)
        @test image_vector(ops.H * vec(p)) == full_B(opsB.H * vec(pB))
        acc = build_classified_viscous_operator(ops, nu) * u .+ classified_viscous_affine_load(ops, nu, b, tau)
        accB = build_classified_viscous_operator(opsB, nuB) * uB .+ classified_viscous_affine_load(opsB, nuB, bB, tauB)
        @test image_vector(acc) == full_B(accB)
        # Open-boundary rows.
        if !isempty(ops.pressure_faces)
            pf = [_CQ(k, 3) for k in eachindex(ops.pressure_faces)]
            pfB = classified_velocity_vector(opsB, _cb_image_faces(_cb_pressure_full(ops, pf)..., s, 1)...)[opsB.pressure_faces]
            G = _cb_cells(g; seed=3)
            GB = _cb_image_cells(G, s)
            imageP_scalar(w) = _cb_image_faces(_cb_pressure_full(ops, w)..., s, 1)
            imageP_vector(w) = _cb_image_faces(_cb_pressure_full(ops, w)..., s, -1)
            @test imageP_scalar(classified_boundary_extrapolation(ops, z)) ==
                  _cb_pressure_full(opsB, classified_boundary_extrapolation(opsB, zB))
            @test imageP_vector(classified_traction_load(ops, nu, G, pf)) ==
                  _cb_pressure_full(opsB, classified_traction_load(opsB, nuB, GB, pfB))
            @test imageP_vector(classified_open_face_acceleration(ops, U, V, G)) ==
                  _cb_pressure_full(opsB, classified_open_face_acceleration(opsB, UB, VB, GB))
        end
        # Resource operator: a permutation of the cells.
        inflow, dirichlet = _cb_resource_data(g)
        Dr = [_CQ(1, 3) + _CQ(i, 7 + j) for i in 1:g.Nx, j in 1:g.Ny]
        d = [_CQ(mod(i * j, 3), 5) for i in 1:g.Nx, j in 1:g.Ny]
        A, sA = assemble_classified_resource_operator(ops, U, V, Dr, d; inflow=inflow, dirichlet=dirichlet)
        AB, sB = assemble_classified_resource_operator(opsB, UB, VB, _cb_image_cells(Dr, s), _cb_image_cells(d, s);
            inflow=_cb_image_side_data(inflow, s), dirichlet=_cb_image_side_data(dirichlet, s))
        perm = vec(_cb_image_cells(reshape(1:(g.Nx * g.Ny), g.Nx, g.Ny), s))
        @test Matrix(A)[perm, perm] == Matrix(AB)
        @test sA[perm] == sB
    end
end

# ------------------------------------------------------------------------------
# Equivalence with the channel operators
# ------------------------------------------------------------------------------

_cb_bits(A::SparseMatrixCSC) = (size(A), A.colptr, A.rowval, A.nzval)
_cb_identical(A::SparseMatrixCSC, B::SparseMatrixCSC) = isequal(_cb_bits(A), _cb_bits(B))
_cb_identical(a, b) = isequal(a, b)

@testset "Classified operators: exact equivalence with the channel operators" begin
    for n in (1, 2, 3)
        Nx, Ny = 2 + n, 3 + n
        dx, dy = _cb_widths(Nx, 3), _cb_widths(Ny, 5)
        channel = build_open_channel_operators(
            EulerianFSI.OpenChannelOperators.OpenChannelGeometry(Nx, Ny, dx, dy, _cb_axis(dx, true), _cb_axis(dy, false))
        )
        ops = build_classified_operators(ClassifiedMACGeometry(Nx, Ny, dx, dy, _cb_axis(dx, true), _cb_axis(dy, false);
                                                              periodic_x=true, periodic_y=false, bottom=:wall, top=:pressure))
        @test ops.D == channel.D && ops.H == channel.H && ops.X == channel.X && ops.Y == channel.Y && ops.S == channel.S
        @test ops.velocity_mass == channel.velocity_mass && ops.cell_volume == channel.cell_volume
        @test ops.corner_weight == channel.corner_weight
        nu = [1 + _CQ(i + 2j, 9) for i in 1:Nx, j in 1:Ny]
        @test build_classified_viscous_operator(ops, nu) == build_open_channel_viscous_operator(channel, nu)
        G = [_CQ(2i - j, 5) for i in 1:Nx, j in 1:Ny]
        p = [_CQ(i, 3) for i in 1:Nx]
        @test classified_traction_load(ops, nu, G, p) == open_channel_outlet_traction_load(channel, nu, G, p)
        # The prescribed parts are the zero wall velocity and zero traces.
        @test iszero(classified_viscous_affine_load(ops, nu, zeros(_CQ, ops.nprescribed), zeros(_CQ, Nx * 2)))
    end
    # A single periodic column, as allowed by the channel geometry.
    dy = _cb_widths(4, 5)
    channel = build_open_channel_operators(EulerianFSI.OpenChannelOperators.OpenChannelGeometry(1, 4, [_CQ(1, 4)], dy, fill(_CQ(1, 4), 2), _cb_axis(dy, false)))
    ops = build_classified_operators(ClassifiedMACGeometry(1, 4, [_CQ(1, 4)], dy, fill(_CQ(1, 4), 2), _cb_axis(dy, false);
                                                          periodic_x=true, periodic_y=false, bottom=:wall, top=:pressure))
    @test ops.D == channel.D && ops.H == channel.H && ops.S == channel.S
    nu = [1 + _CQ(j, 9) for i in 1:1, j in 1:4]
    @test build_classified_viscous_operator(ops, nu) == build_open_channel_viscous_operator(channel, nu)
end

@testset "Classified operators: bitwise regression against the channel operators" begin
    # The classified assembly pushes the same entries in the same order and
    # evaluates the same expressions, so every floating-point result is
    # bitwise identical, sparse structure included.
    for (Nx, Ny, Lx, Ly, stretch) in ((5, 5, 1.0, 1.0, :uniform), (7, 4, 2.0, 1.0, :uniform),
                                      (6, 9, 1.0, 1.5, :chebyshev_edges), (4, 6, 0.7, 1.3, :tanh_edges))
        grid = generate_grid(Lx, Ly, Nx, Ny; stretch_x=:uniform, stretch_y=stretch)
        metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
        channel = build_open_channel_operators(metrics)
        ops = build_classified_operators(ClassifiedMACGeometry(metrics; bottom=:wall, top=:pressure))
        for (a, c) in ((channel.D, ops.D), (channel.H, ops.H), (channel.X, ops.X), (channel.Y, ops.Y), (channel.S, ops.S),
                       (channel.velocity_mass, ops.velocity_mass), (channel.cell_volume, ops.cell_volume),
                       (channel.corner_weight, ops.corner_weight))
            @test _cb_identical(a, c)
        end
        nu = [0.1 + 0.05 * sin(i + 2j)^2 for i in 1:Nx, j in 1:Ny]
        L = build_open_channel_viscous_operator(channel, nu)
        @test _cb_identical(open_channel_corner_viscosity(channel, nu), classified_corner_viscosity(ops, nu))
        @test _cb_identical(L, build_classified_viscous_operator(ops, nu))
        G = [0.3 + 0.1 * cos(i - j) for i in 1:Nx, j in 1:Ny]
        p = [0.2 * i - 0.3 for i in 1:Nx]
        @test _cb_identical(top_boundary_extrapolation(channel, nu .* G), classified_boundary_extrapolation(ops, nu .* G))
        @test _cb_identical(open_channel_outlet_traction_load(channel, nu, G, p), classified_traction_load(ops, nu, G, p))
        for (b, gamma) in ((0.0, 1.0), (0.013, 0.02), (0.5, 0.5))
            @test _cb_identical(build_open_channel_saddle_matrix(channel, L, b, gamma), build_classified_saddle_matrix(ops, L, b, gamma))
        end
        U = [0.3 * sin(1.3i + j) for i in 1:(Nx + 1), j in 1:Ny]
        U[Nx + 1, :] .= U[1, :]
        V = [j == 1 ? 0.0 : 0.2 * cos(i + 0.7j) for i in 1:Nx, j in 1:(Ny + 1)]
        u = open_channel_velocity_vector(channel, U, V)
        @test _cb_identical(u, classified_velocity_vector(ops, U, V))
        U1, V1, U2, V2 = zeros(Nx + 1, Ny), zeros(Nx, Ny + 1), zeros(Nx + 1, Ny), zeros(Nx, Ny + 1)
        open_channel_velocity_arrays!(U1, V1, channel, u)
        classified_velocity_arrays!(U2, V2, ops, u)
        @test _cb_identical(U1, U2) && _cb_identical(V1, V2)
        # The outlet rows of the scheme's explicit acceleration (convection and
        # growth terms, the first two terms of its sum).
        half = metrics.dy_f[Ny + 1] / 2
        rows = [-((V[i, Ny + 1]^2 - (metrics.wB_f2cy[Ny] * V[i, Ny] + metrics.wT_f2cy[Ny] * V[i, Ny + 1])^2) / half) +
                G[i, Ny] * V[i, Ny + 1] for i in 1:Nx]
        @test _cb_identical(rows, classified_open_face_acceleration(ops, U, V, G))
        # Resource operator with every combination of the channel data.
        Dr = [0.05 + 0.01 * i * j for i in 1:Nx, j in 1:Ny]
        d = [0.01 * max(i - j, 0) for i in 1:Nx, j in 1:Ny]
        c_in = [0.5 + 0.1 * i for i in 1:Nx]
        for (bottom, top) in ((nothing, nothing), (fill(0.3, Nx), nothing), (nothing, fill(0.7, Nx)), (fill(0.3, Nx), fill(0.7, Nx)))
            A1, s1 = assemble_resource_mass_operator(channel.geometry, U, V, Dr, d;
                                                     inflow_top=c_in, bottom_dirichlet=bottom, top_dirichlet=top)
            dirichlet = merge(bottom === nothing ? NamedTuple() : (bottom=bottom,), top === nothing ? NamedTuple() : (top=top,))
            A2, s2 = assemble_classified_resource_operator(ops, U, V, Dr, d; inflow=(top=c_in,), dirichlet=dirichlet)
            @test _cb_identical(A1, A2) && _cb_identical(s1, s2)
        end
    end
end

@testset "Classified operators: the scheme runs bitwise with the classified channel operators" begin
    # A predictor-corrector context whose channel operators are assembled by the
    # classified layer reproduces the standard trajectory bitwise.
    N = 5
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
    boundary = OpenChannelBoundaryData(phi_inflow=0.2, resource_inflow=0.9, outlet_pressure=(x, t) -> 0.1 * sin(2pi * x) + t)
    models = FSIModels(growth_source=SaturatingResourceGrowth(0.5, 1.0), viscosity=HarmonicPhaseViscosity(0.1, 0.5),
                       diffusivity=HarmonicPhaseDiffusivity(0.05, 0.025), resource_consumption=SaturatingResourceConsumption(0.3, 1.0),
                       elastic_stress=LinearInternalTensorStress(0.5), phase_field_method=PirozzoliUWCDIPhaseField(N))
    numerics = IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary))
    reference = build_imex_context(metrics, models; numerics=numerics)
    c = build_classified_operators(ClassifiedMACGeometry(metrics; bottom=:wall, top=:pressure))
    injected_ops = OpenChannelMACOperators{Float64}(OpenChannelGeometry(metrics), c.D, c.H, c.velocity_mass,
                                                    c.cell_volume, c.X, c.Y, c.S, c.corner_weight)
    injected = IMEXContext(reference.metrics, reference.bcs, reference.models, reference.numerics,
                           nothing, nothing, injected_ops)
    xc, yc = grid.x_p, grid.y_p
    function state()
        phi = [0.5 + 0.45 * tanh((0.3 - hypot(x - 0.5, y - 0.4)) / 0.1) for x in xc, y in yc]
        c0 = [1.0 + 0.2 * cos(2pi * x) * y for x in xc, y in yc]
        U = [0.2 * sin(2pi * (i - 1) / N) * cos(pi * yc[j]) for i in 1:(N + 1), j in 1:N]
        U[N + 1, :] .= U[1, :]
        V = [j == 1 ? 0.0 : 0.1 * sin(2pi * xc[i]) * (j - 1) / N for i in 1:N, j in 1:(N + 1)]
        return FSIState(U, V, phi, c0, ones(N, N), ones(N, N), zeros(N, N))
    end
    runs = map((reference, injected)) do context
        s = state()
        work = allocate_imex_workspace(metrics)
        make_velocity_compatible!(s, context, work)
        reports = [integrate_step!(s, (k - 1) * 0.01, 0.01, context, work) for k in 1:3]
        (s, reports, diagnostic_pressure(s, 0.03, context, work))
    end
    for name in fieldnames(FSIState)
        @test isequal(getfield(runs[1][1], name), getfield(runs[2][1], name))
    end
    @test isequal(runs[1][3], runs[2][3])
    @test all(isequal(getfield(a, f), getfield(b, f)) for (a, b) in zip(runs[1][2], runs[2][2])
              for f in fieldnames(PredictorCorrectorStepReport))
end

# ------------------------------------------------------------------------------
# Saddle-point systems and the pressure gauge
# ------------------------------------------------------------------------------

@testset "Classified operators: saddle systems, pressure gauge and incompatible data" begin
    for (name, _) in _CB_CONFIGURATIONS
        g = _cb_configuration(name)
        ops = build_classified_operators(g)
        nc = g.Nx * g.Ny
        nu = _cb_viscosity(g)
        L = build_classified_viscous_operator(ops, nu)
        r = _cb_free(ops; seed=3)
        gdata = vec(_cb_cells(g; seed=4))
        closed = name in _CB_CLOSED
        if closed
            # Make the data compatible, <1, g>_W = 0.
            gdata[1] -= sum(ops.cell_volume .* gdata) / ops.cell_volume[1]
        end
        for (b, gamma) in ((_CQ(0), _CQ(1)), (_CQ(1, 3), _CQ(1, 5)))
            sol = solve_classified_saddle(ops, L, b, gamma, r, gdata)
            @test (I - b * Matrix(L)) * sol.u .+ gamma .* (Matrix(ops.H) * sol.p) == r
            @test Matrix(ops.D) * sol.u == gdata
            @test iszero(sol.multiplier)
            closed && @test iszero(sum(ops.cell_volume .* sol.p))
        end
        if closed
            # Incompatible data are refused before any solve, in exact and in
            # floating-point arithmetic.
            bad = copy(gdata)
            bad[2] += _CQ(1, 100)
            @test_throws ArgumentError solve_classified_saddle(ops, L, 1, 1, r, bad)
            gf = _cb_geometry(5, 4; Dict(_CB_CONFIGURATIONS)[name]..., h=0.25)
            gf = ClassifiedMACGeometry(5, 4, Float64.(gf.dx_c), Float64.(gf.dy_c), Float64.(gf.dx_f), Float64.(gf.dy_f);
                                       periodic_x=gf.periodic_x, periodic_y=gf.periodic_y,
                                       left=_cb_side(gf.left), right=_cb_side(gf.right),
                                       bottom=_cb_side(gf.bottom), top=_cb_side(gf.top))
            opsf = build_classified_operators(gf)
            Lf = build_classified_viscous_operator(opsf, Float64.(nu))
            gf_data = Float64.(gdata) .- sum(opsf.cell_volume .* Float64.(gdata)) / sum(opsf.cell_volume)
            sol = solve_classified_saddle(opsf, Lf, 0.1, 0.1, Float64.(r), gf_data)
            @test maximum(abs, opsf.D * sol.u .- gf_data) <= 1e-12
            @test abs(sum(opsf.cell_volume .* sol.p)) <= 1e-13
            @test abs(sol.multiplier) <= 1e-13
            gf_bad = copy(gf_data)
            gf_bad[1] += 1e-6
            err = try solve_classified_saddle(opsf, Lf, 0.1, 0.1, Float64.(r), gf_bad); nothing catch e; e end
            @test err isa ArgumentError && occursin("Incompatible divergence data", err.msg)
        end
    end
end

@testset "Classified operators: the pressure solve and its gauge" begin
    for (name, _) in _CB_CONFIGURATIONS
        g = _cb_configuration(name)
        ops = build_classified_operators(g)
        D, H = Matrix(ops.D), Matrix(ops.H)
        closed = name in _CB_CLOSED
        rhs = vec(_cb_cells(g; seed=6))
        closed && (rhs[1] -= sum(ops.cell_volume .* rhs) / ops.cell_volume[1])
        sol = solve_classified_pressure(ops, rhs)
        @test D * (H * sol.p) == rhs
        @test iszero(sol.multiplier)
        closed && @test iszero(sum(ops.cell_volume .* sol.p))
        # D H p = D w gives the M-orthogonal projection w - H p onto ker D;
        # on a closed domain D w is compatible for every w.
        w = _cb_free(ops; seed=7)
        pw = solve_classified_pressure(ops, D * w).p
        projected = w .- H * pw
        @test iszero(D * projected)
        @test iszero(transpose(H * pw) * Diagonal(ops.velocity_mass) * projected)
        if closed
            # Any defect is refused in exact arithmetic, before the solve.
            bad = copy(rhs)
            bad[2] += _CQ(1, 10^6)
            err = try solve_classified_pressure(ops, bad); nothing catch e; e end
            @test err isa ArgumentError && occursin("does not absorb incompatible data", err.msg)
        end
    end
    # Floating point on the closed cavity. The divergence of a large field
    # with cancelling face fluxes is compatible in exact arithmetic, but its
    # weighted sum carries the rounding of the fluxes; the bound must then be
    # taken from sum_K W_K (|D| |w|)_K. A defect well above that bound is
    # still refused, and the multiplier of an accepted solve stays at the
    # rounding level of the bound.
    g = _cb_geometry(6, 5; h=0.25)
    g = ClassifiedMACGeometry(6, 5, Float64.(g.dx_c), Float64.(g.dy_c), Float64.(g.dx_f), Float64.(g.dy_f);
                              periodic_x=false, periodic_y=false)
    ops = build_classified_operators(g)
    psi = [sin(1.3 * i + 0.7 * j) * (i - 1) * (7 - i) * (j - 1) * (6 - j) for i in 1:7, j in 1:6]   # zero on the boundary
    U = zeros(7, 5)
    V = zeros(6, 6)
    for j in 1:5, i in 2:6
        U[i, j] = 1e8 * (psi[i, j + 1] - psi[i, j]) / g.dy_c[j]
    end
    for j in 2:5, i in 1:6
        V[i, j] = -1e8 * (psi[i + 1, j] - psi[i, j]) / g.dx_c[i]
    end
    w = classified_velocity_vector(ops, U, V) .+ [sin(3.0 * k) for k in 1:ops.nfree]
    rhs = ops.D * w
    scale = sum(ops.cell_volume .* (abs.(ops.D) * abs.(w)))
    sol = solve_classified_pressure(ops, rhs; scale=scale)
    @test abs(sum(ops.cell_volume .* sol.p)) <= 1e-12 * maximum(abs, sol.p)
    @test abs(sol.multiplier) * sum(ops.cell_volume) <= 64 * 30 * eps() * scale
    @test maximum(abs, ops.D * (ops.H * sol.p) .- rhs) <= 1e-6 * maximum(abs, rhs)
    shifted = rhs .+ 1e-6 * scale / sum(ops.cell_volume)
    @test_throws ArgumentError solve_classified_pressure(ops, shifted; scale=scale)
    @test_throws DimensionMismatch solve_classified_pressure(ops, zeros(29))
    # With a pressure face D H is invertible and no gauge is imposed.
    open = build_classified_operators(ClassifiedMACGeometry(6, 5, g.dx_c, g.dy_c, g.dx_f, g.dy_f;
                                                            periodic_x=false, periodic_y=false, top=:pressure))
    sol = solve_classified_pressure(open, ones(30))
    @test sol.multiplier == 0 && maximum(abs, open.D * (open.H * sol.p) .- 1) <= 1e-12
end

# ------------------------------------------------------------------------------
# Consistency
# ------------------------------------------------------------------------------

@testset "Classified operators: plane Couette flow with a moving wall is exact" begin
    # nu constant, u = y on a non-uniform grid, wall at rest at y = 0 and wall
    # moving with speed 1 at the top: the viscous acceleration L u + l vanishes
    # exactly; the moving-wall trace enters l only through the vertex shears.
    for periodic_x in (true, false)
        classes = periodic_x ? (bottom=:wall, top=:wall) : (left=:pressure, right=:pressure, bottom=:wall, top=:wall)
        g = _cb_geometry(5, 6; periodic_x=periodic_x, classes...)
        ops = build_classified_operators(g)
        y = vcat(0, cumsum(g.dy_c))
        yc = (y[1:end-1] .+ y[2:end]) ./ 2
        U = [yc[j] / y[end] for i in 1:(g.Nx + 1), j in 1:g.Ny]
        V = zeros(_CQ, g.Nx, g.Ny + 1)
        u = classified_velocity_vector(ops, U, V)
        tau = classified_tangential_traces(ops; top=1)
        nu = fill(_CQ(3, 7), g.Nx, g.Ny)
        L = build_classified_viscous_operator(ops, nu)
        l = classified_viscous_affine_load(ops, nu, zeros(_CQ, ops.nprescribed), tau)
        @test iszero(L * u .+ l)
        @test !iszero(l)
    end
    # The moving-wall data in the velocity gradient (log-tensor kinematics) and
    # in the convection: exact gradient, zero convection.
    grid = generate_grid(1.0, 1.0, 6, 6; stretch_x=:uniform, stretch_y=:chebyshev_edges)
    metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
    px = Periodic()
    bc_U = BoundaryConditionSetup(px, px, Dirichlet(0.0), Dirichlet(1.0))
    bc_V = BoundaryConditionSetup(px, px, Dirichlet(0.0), Dirichlet(0.0))
    U = [grid.y_p[j] for i in 1:7, j in 1:6]
    V = zeros(6, 7)
    du_dx, du_dy, dv_dx, dv_dy = velocity_gradient(U, V, metrics, bc_U, bc_V)
    @test maximum(abs, du_dy .- 1) <= 1e-13 && iszero(du_dx) && iszero(dv_dx) && iszero(dv_dy)
    resting = BoundaryConditionSetup(px, px, Dirichlet(0.0), Dirichlet(0.0))
    @test maximum(abs, velocity_gradient(U, V, metrics, resting, bc_V)[2][:, end] .- 1) > 0.5
    Cu, Cv = conservative_convection(U, V, metrics, bc_U, bc_V)
    @test iszero(Cu) && iszero(Cv)
end

"""Fourth-order central difference of `f` along `direction` (1 = x, 2 = y)."""
function _cb_derivative(f, x, y, direction; step=1e-3)
    e = direction == 1 ? (step, 0.0) : (0.0, step)
    g(k) = f(x + k * e[1], y + k * e[2])
    return (-g(2) + 8g(1) - 8g(-1) + g(-2)) / (12step)
end

@testset "Classified operators: variable-viscosity open-boundary traction in four orientations" begin
    # Local coordinates of an open side: s along the side (periodic), eta the
    # distance from the side into the domain; the opposite side is a wall
    # moving with the tangential velocity of the field. With
    #   u_s = sin(2 pi s) eta (2 - eta),   u_n = (1 - eta)(cos(2 pi s)(1 + 2 eta)/2 + 3/10),
    #   nu = 1 + cos(2 pi s)/4 + (1 - eta)^2/2,
    # the tangential velocity vanishes on the open side, where G = 3/10 - cos(2 pi s)/2
    # and the outward derivative d_n nu = 1 are nonzero.
    # The normal row of a pressure face, L u + l plus the viscous part
    # s 2 EX(nu G)/d of the traction load, approximates the normal component of
    # div(2 nu D(u)) with an O(h) error; the variant with the cell viscosity,
    # s 2 nu_K EX(G)/d, leaves an O(1) residual: it converges to the row minus
    # 2 (d nu) G, with the derivative along the coordinate normal to the face,
    # whatever the orientation. With the spherical stress -nu G I added through the stress
    # divergence, the row approximates div(2 nu (D(u) - G/2 I)); omitting the
    # traction makes the row diverge.
    us(s, eta) = sin(2pi * s) * eta * (2 - eta)
    un(s, eta) = (1 - eta) * (cos(2pi * s) * (1 + 2eta) / 2 + 0.3)
    nus(s, eta) = 1 + cos(2pi * s) / 4 + (1 - eta)^2 / 2
    orientations = (
        top = (periodic_x=true, classes=(bottom=:wall, top=:pressure), local_coordinates=(x, y) -> (x, 1 - y),
               velocity=(s, e) -> (us(s, e), un(s, e))),
        bottom = (periodic_x=true, classes=(bottom=:pressure, top=:wall), local_coordinates=(x, y) -> (x, y),
                  velocity=(s, e) -> (us(s, e), -un(s, e))),
        left = (periodic_x=false, classes=(left=:pressure, right=:wall), local_coordinates=(x, y) -> (y, x),
                velocity=(s, e) -> (-un(s, e), us(s, e))),
        right = (periodic_x=false, classes=(left=:wall, right=:pressure), local_coordinates=(x, y) -> (y, 1 - x),
                 velocity=(s, e) -> (un(s, e), us(s, e))),
    )
    for (side, o) in pairs(orientations)
        uf(x, y) = o.velocity(o.local_coordinates(x, y)...)[1]
        vf(x, y) = o.velocity(o.local_coordinates(x, y)...)[2]
        nuf(x, y) = nus(o.local_coordinates(x, y)...)
        dx(f) = (x, y) -> _cb_derivative(f, x, y, 1)
        dy(f) = (x, y) -> _cb_derivative(f, x, y, 2)
        shear(x, y) = nuf(x, y) * (dy(uf)(x, y) + dx(vf)(x, y))
        Gf(x, y) = dx(uf)(x, y) + dy(vf)(x, y)
        fx(x, y) = dx((a, b) -> 2nuf(a, b) * dx(uf)(a, b))(x, y) + dy(shear)(x, y)
        fy(x, y) = dx(shear)(x, y) + dy((a, b) -> 2nuf(a, b) * dy(vf)(a, b))(x, y)
        sphx(x, y) = dx((a, b) -> nuf(a, b) * Gf(a, b))(x, y)
        sphy(x, y) = dy((a, b) -> nuf(a, b) * Gf(a, b))(x, y)
        corrected, frozen, complete, omitted, missing_term = Float64[], Float64[], Float64[], Float64[], Float64[]
        for N in (8, 16, 32, 64)
            grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
            metrics = build_mesh_metrics(grid; periodic_x=o.periodic_x, periodic_y=!o.periodic_x)
            ops = build_classified_operators(ClassifiedMACGeometry(metrics; o.classes...))
            g = ops.geometry
            xf, yf = grid.x_u, grid.y_v
            U = [uf(xf[i], grid.y_p[j]) for i in 1:(N + 1), j in 1:N]
            V = [vf(grid.x_p[i], yf[j]) for i in 1:N, j in 1:(N + 1)]
            o.periodic_x ? (U[N + 1, :] .= U[1, :]) : (V[:, N + 1] .= V[:, 1])
            # Wall data: zero normal velocity, tangential velocity of the field.
            b = classified_prescribed_velocity(ops, U, V)
            @test maximum(abs, b) <= 1e-15
            b .= 0.0
            classified_velocity_arrays!(U, V, ops, classified_velocity_vector(ops, U, V), b)
            wall_side = side === :top ? :bottom : side === :bottom ? :top : side === :left ? :right : :left
            positions = wall_side in (:bottom, :top) ? xf[1:ops.nvx] : yf[1:ops.nvy]
            wall_coordinate = wall_side === :bottom ? 0.0 : wall_side === :top ? 1.0 : wall_side === :left ? 0.0 : 1.0
            values = wall_side in (:bottom, :top) ? [uf(p, wall_coordinate) for p in positions] :
                                                    [vf(wall_coordinate, p) for p in positions]
            tau = classified_tangential_traces(ops; NamedTuple{(wall_side,)}((values,))...)
            nu = [nuf(grid.x_p[i], grid.y_p[j]) for i in 1:N, j in 1:N]
            G = divergence(U, V, metrics)
            u = classified_velocity_vector(ops, U, V)
            acc = build_classified_viscous_operator(ops, nu) * u .+ classified_viscous_affine_load(ops, nu, b, tau)
            EXnuG = classified_boundary_extrapolation(ops, nu .* G)
            EXG = classified_boundary_extrapolation(ops, G)
            Sx, Sy = symmetric_stress_divergence(-nu .* G, -nu .* G, zeros(N, N), metrics)
            err = zeros(5)
            for (k, f) in enumerate(ops.pressure_faces)
                s, d, K = ops.pressure_sign[k], ops.pressure_half[k], ops.pressure_cell[k]
                i, j = mod1(K, N), (K - mod1(K, N)) ÷ N + 1
                if side in (:left, :right)
                    face = side === :left ? 1 : N + 1
                    x, y, exact, spherical, Dh, direction = xf[face], grid.y_p[j], fx, sphx, Sx[face, j], 1
                else
                    face = side === :bottom ? 1 : N + 1
                    x, y, exact, spherical, Dh, direction = grid.x_p[i], yf[face], fy, sphy, Sy[i, face], 2
                end
                target = exact(x, y)
                row = acc[f] + s * 2EXnuG[k] / d
                term = 2 * _cb_derivative(nuf, x, y, direction) * Gf(x, y)
                err[1] = max(err[1], abs(row - target))
                err[2] = max(err[2], abs(acc[f] + s * 2nu[K] * EXG[k] / d - (target - term)))
                err[5] = max(err[5], abs(term))
                err[3] = max(err[3], abs(row + Dh - (target - spherical(x, y))))
                err[4] = max(err[4], abs(acc[f] + Dh - (target - spherical(x, y))))
            end
            push!(corrected, err[1]); push!(frozen, err[2]); push!(complete, err[3]); push!(omitted, err[4])
            push!(missing_term, err[5])
        end
        @test all(1.6 .< corrected[1:3] ./ corrected[2:4] .< 2.4)
        @test all(1.6 .< complete[1:3] ./ complete[2:4] .< 2.4)
        # The cell-viscosity variant converges, at first order, to the normal
        # row minus 2 (d nu) G, which differs from it by up to 2 x 0.8 here.
        @test all(1.6 .< frozen[1:3] ./ frozen[2:4] .< 2.4)
        @test 1.5 < missing_term[end] < 1.7
        @test all(omitted[2:4] ./ omitted[1:3] .> 1.8)
    end
end

@testset "Classified operators: Poiseuille flow between pressure faces" begin
    # Channel [0, 4] x [0, 1], walls at y = 0 and y = 1, pressure faces at
    # x = 0 (p = 2.4) and x = 4 (p = 0), nu = 0.05. The continuous solution is
    # u = A y (1 - y), A = 2.4/(2 nu 4) = 6, of mean 1, with p linear. The
    # discrete steady solution of L u + l - H p + E_Gamma = 0, D u = 0 is derived
    # in closed form: V = 0, p linear and U_j = A (y_j (1 - y_j) + h^2/4) on
    # every x-face, the wall rows (U_2 - 3 U_1)/h^2 carrying the O(1)
    # truncation of the half-distance trace. Hence the error against the
    # continuous profile is A h^2/4 = 1.5 h^2 at every face, and the discrete
    # mean velocity is 1 + 2 h^2, not 1.
    nu, dp, A = 0.05, 2.4, 6.0
    errors = Float64[]
    for Ny in (8, 16, 32)
        Nx = 4Ny
        h = 1.0 / Ny
        grid = generate_grid(4.0, 1.0, Nx, Ny; stretch_x=:uniform, stretch_y=:uniform)
        metrics = build_mesh_metrics(grid; periodic_x=false, periodic_y=false)
        ops = build_classified_operators(ClassifiedMACGeometry(metrics; left=:pressure, right=:pressure))
        @test all(in((:left, :right)), ops.pressure_side)
        L = build_classified_viscous_operator(ops, fill(nu, Nx, Ny))
        data = [side === :left ? dp : 0.0 for side in ops.pressure_side]
        load = zeros(ops.nfree)
        load[ops.pressure_faces] .= classified_traction_load(ops, fill(nu, Nx, Ny), zeros(Nx, Ny), data)
        K = [L (-ops.H); ops.D spzeros(Nx * Ny, Nx * Ny)]
        solution = lu(K) \ vcat(-load, zeros(Nx * Ny))
        U, V = _cb_full(ops, solution[1:ops.nfree], zeros(ops.nprescribed))
        p = reshape(solution[ops.nfree + 1:end], Nx, Ny)
        exact = [A * y * (1 - y) for y in grid.y_p]
        error = maximum(abs(U[i, j] - exact[j]) for i in 1:(Nx + 1), j in 1:Ny)
        push!(errors, error)
        @test abs(error - A * h^2 / 4) <= 1e-11
        @test maximum(abs(U[i, j] - A * (grid.y_p[j] * (1 - grid.y_p[j]) + h^2 / 4)) for i in 1:(Nx + 1), j in 1:Ny) <= 1e-11
        @test maximum(abs, V) <= 1e-11
        @test maximum(abs(p[i, j] - dp * (1 - grid.x_p[i] / 4)) for i in 1:Nx, j in 1:Ny) <= 1e-10
        @test abs(sum(U[1, :]) / Ny - (1 + 2h^2)) <= 1e-11
        # The open-face rows carry no convection for this parallel flow.
        @test maximum(abs, classified_open_face_acceleration(ops, U, V, zeros(Nx, Ny))) <= 1e-9
    end
    @test all(abs.(log2.(errors[1:2] ./ errors[2:3]) .- 2) .< 1e-6)
end

# ------------------------------------------------------------------------------
# Resource operator
# ------------------------------------------------------------------------------

@testset "Classified operators: positive resource operator with inflow on several sides" begin
    for (name, _) in _CB_CONFIGURATIONS
        g = _cb_configuration(name)
        ops = build_classified_operators(g)
        nc = g.Nx * g.Ny
        u, b = _cb_free(ops; seed=5), _cb_prescribed(ops)
        U, V = _cb_full(ops, u, b)
        inflow, dirichlet = _cb_resource_data(g)
        Dr = [_CQ(1, 3) + _CQ(i, 7 + j) for i in 1:g.Nx, j in 1:g.Ny]
        d = [_CQ(mod(i * j, 3), 5) for i in 1:g.Nx, j in 1:g.Ny]
        A, s = assemble_classified_resource_operator(ops, U, V, Dr, d; inflow=inflow, dirichlet=dirichlet)
        A = Matrix(A)
        @test all(A[k, l] >= 0 for k in 1:nc, l in 1:nc if k != l)
        @test all(sum(A; dims=1) .<= 0)
        @test all(s .>= 0)
        # Balance: sum(A W y + s) = -sum(W d y) - outward boundary transfers.
        y = [_CQ(2 + i - j, 3) for i in 1:g.Nx, j in 1:g.Ny]
        transfers = classified_resource_boundary_transfers(ops, U, V, y, Dr; inflow=inflow, dirichlet=dirichlet)
        @test sum(A * (ops.cell_volume .* vec(y)) .+ s) == -sum(ops.cell_volume .* vec(d) .* vec(y)) - transfers.total
        # The diffusive transfers split by face class: wall faces, and inlet
        # or pressure faces.
        @test transfers.diffusive_wall + transfers.diffusive_open == sum(values(transfers.diffusive))
        manual_wall, manual_open = zero(_CQ), zero(_CQ)
        for (side, classes, n) in ((:bottom, g.bottom, g.Nx), (:top, g.top, g.Nx), (:left, g.left, g.Ny), (:right, g.right, g.Ny))
            c_D = get(dirichlet, side, nothing)
            (isempty(classes) || c_D === nothing) && continue
            for k in 1:n
                i, j = side === :bottom ? (k, 1) : side === :top ? (k, g.Ny) : side === :left ? (1, k) : (g.Nx, k)
                area = side in (:bottom, :top) ? g.dx_c[i] : g.dy_c[j]
                half = side === :bottom ? g.dy_f[1] / 2 : side === :top ? g.dy_f[g.Ny + 1] / 2 :
                       side === :left ? g.dx_f[1] / 2 : g.dx_f[g.Nx + 1] / 2
                transfer = area * Dr[i, j] / half * (y[i, j] - c_D[k])
                classes[k] === :wall ? (manual_wall += transfer) : (manual_open += transfer)
            end
        end
        @test transfers.diffusive_wall == manual_wall && transfers.diffusive_open == manual_open
        # With a volume source S_c >= 0 the load is s + W S_c, and
        # sum(A W y + s + W S_c) = <1, S_c>_W - <d, y>_W - outward boundary transfers.
        source = [_CQ(mod(i + 2j, 4), 3) for i in 1:g.Nx, j in 1:g.Ny]
        @test any(>(0), source) && all(>=(0), source)
        load = s .+ ops.cell_volume .* vec(source)
        @test sum(A * (ops.cell_volume .* vec(y)) .+ load) ==
              sum(ops.cell_volume .* vec(source)) - sum(ops.cell_volume .* vec(d) .* vec(y)) - transfers.total
        # The configurations with inlets have inflow through prescribed faces.
        if name in ("inlet channel", "mixed", "inlet box")
            @test any(<(0), values(transfers.advective)) || any(s .> 0)
        end
        Id = Matrix{_CQ}(I, nc, nc)
        for beta in (_CQ(1, 10), _CQ(1), _CQ(100))
            @test all(inv(Id - beta .* A) .>= 0)
        end
        lambda = maximum(-A[k, k] for k in 1:nc)
        @test all(Id + A ./ lambda .>= 0)
    end
    # The inflow through an inlet is taken with the inflow value.
    g = _cb_geometry(4, 3; left=:inlet, right=:pressure)
    ops = build_classified_operators(g)
    U = zeros(_CQ, 5, 3)
    V = zeros(_CQ, 4, 4)
    U[1, :] .= [_CQ(1, 2), _CQ(-1, 3), _CQ(0)]      # inflow, outflow and none through the left inlet
    c_in = [_CQ(2), _CQ(5), _CQ(7)]
    A, s = assemble_classified_resource_operator(ops, U, V, ones(_CQ, 4, 3), zeros(_CQ, 4, 3);
                                                 inflow=(left=c_in, right=zeros(_CQ, 3)))
    @test s[1] == g.dy_c[1] * U[1, 1] * c_in[1]
    @test s[1 + 4] == 0
    @test Matrix(A)[5, 5] + sum(Matrix(A)[[6, 1, 9], 5]) == -g.dy_c[2] * (-U[1, 2]) / (g.dx_c[1] * g.dy_c[2])
end

# ------------------------------------------------------------------------------
# Indicator transport with several inflow boundaries
# ------------------------------------------------------------------------------

@testset "Classified operators: indicator bounds and balances with several inflow sides" begin
    # Bounded box (no periodic direction) with inflow and outflow through every
    # side, as through inlets and pressure faces: random non-solenoidal face
    # velocities and inflow data in [0, 1]. At Courant number one over all
    # faces, prescribed ones included, one forward-Euler value and one Heun
    # value stay in [0, 1], and the indicator integral changes by the
    # realized-divergence production minus the boundary outflow of the UWCDI
    # fluxes.
    model_alpha = (1.0, 12.0)
    Nx, Ny = 12, 10
    grid = generate_grid(1.2, 1.0, Nx, Ny; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=false, periodic_y=false)
    seed = Ref(4242)
    rnd() = (seed[] = (1103515245 * seed[] + 12345) % 2^31; seed[] / 2^31 - 0.5)
    _cell_integral(z) = sum(metrics.dx_c[i] * metrics.dy_c[j] * z[i, j] for i in 1:Nx, j in 1:Ny)
    for trial in 1:6, alpha in model_alpha
        model = PirozzoliUWCDIPhaseField(alpha)
        U = [2 * rnd() for i in 1:(Nx + 1), j in 1:Ny]
        V = [2 * rnd() for i in 1:Nx, j in 1:(Ny + 1)]
        phi_in = (left=[clamp(0.5 + 2rnd(), 0.0, 1.0) for j in 1:Ny], right=[isodd(j) ? 1.0 : 0.0 for j in 1:Ny],
                  bottom=[0.37 for i in 1:Nx], top=[clamp(0.5 + 2rnd(), 0.0, 1.0) for i in 1:Nx])
        bc = BoundaryConditionSetup(AdvectiveOutflow(phi_in.left), AdvectiveOutflow(phi_in.right),
                                    AdvectiveOutflow(phi_in.bottom), AdvectiveOutflow(phi_in.top))
        phi = trial <= 3 ?
            [((x - 0.6)^2 + (y - 0.5)^2 <= 0.3^2) ? 1.0 : 0.0 for x in grid.x_p, y in grid.y_p] :
            [clamp(0.5 + rnd(), 0.0, 1.0) for x in grid.x_p, y in grid.y_p]
        # Inflow exists on every side.
        @test any(U[1, :] .> 0) && any(U[end, :] .< 0) && any(V[:, 1] .> 0) && any(V[:, end] .< 0)
        dt = 1.0 / transport_cfl_number(U, V, 1.0, metrics)
        divergence_u = divergence(U, V, metrics)
        R = phase_field_rhs(model, U, V, phi, divergence_u, metrics, bc)
        euler = phi .+ dt .* R
        @test minimum(euler) >= -8 * eps(Float64)
        @test maximum(euler) <= 1.0 + 8 * eps(Float64)
        outflow = EulerianFSI.TimeIntegrationIMEX._phase_boundary_outflow(model, U, V, phi, metrics, bc)
        production = _cell_integral(phi .* divergence_u)
        @test abs(_cell_integral(R) - (production - outflow)) <= 1e-13 * max(1.0, abs(production), abs(outflow))
        # Heun with a second velocity at the same Courant bound.
        U2 = [2 * rnd() for i in 1:(Nx + 1), j in 1:Ny]
        V2 = [2 * rnd() for i in 1:Nx, j in 1:(Ny + 1)]
        dt = min(dt, 1.0 / transport_cfl_number(U2, V2, 1.0, metrics))
        euler = phi .+ dt .* R
        R2 = phase_field_rhs(model, U2, V2, euler, divergence(U2, V2, metrics), metrics, bc)
        heun = phi .+ (0.5 * dt) .* (R .+ R2)
        @test minimum(heun) >= -16 * eps(Float64)
        @test maximum(heun) <= 1.0 + 16 * eps(Float64)
    end
end

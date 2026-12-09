using Test
using LinearAlgebra
using SparseArrays
using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.LogStructureTensor
using EulerianFSI.PhaseFieldMethods: _uwcdi_fluxes

# The predictor-corrector on domains with openings in the sides x = 0 and
# x = Lx, in particular a channel driven by the pressure difference between
# an inlet and an outlet. The checks cover the configuration gate, exact
# algebra (rank, solvability, divergence theorem, pressure datum, and the
# discrete Poiseuille flow as an exact steady solution), the rows of the
# pressure faces, the donors of the transport at faces with inflow and
# outflow, equivalence with openings in the bottom and top sides under the
# transposition (x, y) -> (y, x), the Poiseuille control, balances and bounds
# with simultaneous inflow and outflow, atomic rejection, and second order in
# time on a fixed grid. The helpers `_po_*` are those of
# partially_open_predictor_corrector_tests.jl, included before this file.

const _PCH = EulerianFSI.TimeIntegrationIMEX
const _PCHQ = Rational{BigInt}

# A channel [0, Lx] x [0, 1] with an inlet at x = 0 and an outlet at x = Lx
# over the whole height.
function _pch_channel(Lx, Ny; inlet=0.0, outlet=0.0, phi_inflow=0.0, sigma_inflow=(xx = 1.0, yy = 1.0, xy = 0.0),
                      resource_inflow=1.0, outlet_resource=1.0, kwargs...)
    return PartiallyOpenBoundaryData(
        left_opening=BoundaryOpening((0.0, 1.0); pressure=inlet, phi_inflow=phi_inflow, sigma_inflow=sigma_inflow,
                                     resource_inflow=resource_inflow),
        right_opening=BoundaryOpening((0.0, 1.0); pressure=outlet, resource_inflow=outlet_resource);
        kwargs...,
    )
end

# Two colonies attached to the walls of a channel [0, Lx] x [0, 1], an elastic
# pre-strain, a resource gradient and a sheared inflow profile.
function _pch_colony_state(grid; speed=0.5)
    Nx, Ny = length(grid.x_p), length(grid.y_p)
    Lx = grid.x_u[end]
    colony(x, y) = max(0.5 + 0.45 * tanh((0.3 - hypot(x - 0.35Lx, y)) / 0.06),
                       0.5 + 0.45 * tanh((0.3 - hypot(x - 0.6Lx, 1 - y)) / 0.06))
    phi = [colony(x, y) for x in grid.x_p, y in grid.y_p]
    c = [1.0 - 0.2 * x / Lx + 0.05 * y for x in grid.x_p, y in grid.y_p]
    p = [0.1 * sin(pi * x / Lx) * y for x in grid.x_p, y in grid.y_p]
    q = [0.05 * cos(pi * y) * x / Lx for x in grid.x_p, y in grid.y_p]
    sxx, syy, sxy = similar(p), similar(p), similar(p)
    sigma_from_psi!(sxx, syy, sxy, p, q)
    U = [speed * 4 * y * (1 - y) for x in grid.x_u, y in grid.y_p]
    V = zeros(Nx, Ny + 1)
    return FSIState(U, V, phi, c, sxx, syy, sxy)
end

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

@testset "Pressure-driven channels: the configuration gate and the derived boundary conditions" begin
    h = 1 / 8
    models = _po_models(h)
    build(m, boundary) = build_imex_context(m, models; numerics=_po_numerics(boundary))
    _, cavity = _po_metrics(1.0, 1.0, 8, 8)
    _, channel = _po_metrics(1.0, 1.0, 8, 8; periodic_x=true)
    _, long = _po_metrics(4.0, 1.0, 32, 8)
    # Accepted: an inlet and an outlet over the whole height, partial
    # openings in the sides x = 0 and x = Lx, openings in all four sides.
    for (metrics, boundary, faces) in (
        (long, _pch_channel(4.0, 8), vcat([[(:left, j), (:right, j)] for j in 1:8]...)),
        (cavity, PartiallyOpenBoundaryData(left_opening=BoundaryOpening((0.25, 0.5)), top_velocity=1.0),
         [(:left, 3), (:left, 4)]),
        (cavity, PartiallyOpenBoundaryData(right_opening=BoundaryOpening([(0.0, 0.125), (0.75, 1.0)]),
                                           bottom_opening=BoundaryOpening((0.875, 1.0))),
         [(:right, 1), (:right, 7), (:right, 8), (:bottom, 8)]),
        (cavity, PartiallyOpenBoundaryData(left_opening=BoundaryOpening((0.5, 0.625)),
                                           right_opening=BoundaryOpening((0.125, 0.25)),
                                           bottom_opening=BoundaryOpening((0.25, 0.375)),
                                           top_opening=BoundaryOpening((0.5, 0.625))),
         [(:right, 2), (:left, 5), (:bottom, 3), (:top, 5)]),
    )
        ops = build(metrics, boundary).scheme_operators
        rows = [(s, s in (:left, :right) ? (K - mod1(K, metrics.Nx)) ÷ metrics.Nx + 1 : mod1(K, metrics.Nx))
                for (s, K) in zip(ops.pressure_side, ops.pressure_cell)]
        @test rows == faces
    end
    # A periodic side has no opening.
    @test occursin("cannot have an opening", _po_message(() -> build(channel, PartiallyOpenBoundaryData(
        bottom_opening=BoundaryOpening((0.25, 0.5)), left_opening=BoundaryOpening((0.25, 0.5))))))
    # Whole faces of the side, in the coordinate y.
    for intervals in ((0.3, 0.5), (0.25, 0.55), (0.5, 1.25))
        @test occursin("grid lines", _po_message(() -> build(cavity, PartiallyOpenBoundaryData(
            right_opening=BoundaryOpening(intervals)))))
    end
    # The tangential velocity of the side vanishes at the vertices of its
    # openings, junctions included; elsewhere it is free.
    opening = BoundaryOpening((0.25, 0.5))
    @test occursin("vertex 3", _po_message(() -> build(cavity, PartiallyOpenBoundaryData(
        left_opening=opening, left_velocity=1.0))))
    @test _po_refused(() -> build(cavity, PartiallyOpenBoundaryData(right_opening=opening,
                                                                   right_velocity=vcat(zeros(4), 1.0, zeros(4)))))
    walls = vcat(1.0, 2.0, zeros(3), 3.0, 2.0, 1.0, 0.5)
    @test build(cavity, PartiallyOpenBoundaryData(right_opening=opening, right_velocity=walls)) isa IMEXContext
    @test occursin("must vanish at its vertex", _po_message(() -> integrate_step!(
        _po_disk_state(_po_metrics(1.0, 1.0, 8, 8)[1]), 0.5, 0.01,
        build(cavity, PartiallyOpenBoundaryData(left_opening=opening, left_velocity=(y, t) -> t)),
        allocate_imex_workspace(cavity))))
    # Vector data have one value per face of the opening.
    @test_throws DimensionMismatch build(cavity, PartiallyOpenBoundaryData(
        left_opening=BoundaryOpening((0.25, 0.5); pressure=[1.0, 2.0, 3.0])))
    @test build(cavity, PartiallyOpenBoundaryData(
        left_opening=BoundaryOpening((0.25, 0.5); pressure=[1.0, 2.0], resource_inflow=[0.5, 0.0]))) isa IMEXContext

    # Derived boundary conditions: an opened side x = 0 or x = Lx carries the
    # open entries for the normal velocity U, the scalars and the correction;
    # the tangential velocity V stays scheme-owned.
    boundary = _pch_channel(4.0, 8; bottom_velocity=0.0, resource_bottom=Dirichlet(0.5))
    bcs = partially_open_boundary_conditions(boundary, long)
    for side in (:left, :right)
        @test getfield(bcs.U, side) === AdvectiveOutflow(nothing)
        @test getfield(bcs.V, side) === Dirichlet(nothing)
        @test getfield(bcs.correction, side) === Dirichlet(nothing)
        @test getfield(bcs.phi, side) === AdvectiveOutflow(nothing)
        @test getfield(bcs.sigma.xy, side) === AdvectiveOutflow(nothing)
        @test getfield(bcs.resource, side) === AdvectiveOutflow(nothing)
    end
    @test bcs.V.bottom === Dirichlet(0.0) && bcs.U.bottom === Dirichlet(nothing)
    @test bcs.resource.bottom === Dirichlet(nothing) && bcs.resource.top === Neumann(0.0)
    @test build_imex_context(long, bcs, models; numerics=_po_numerics(boundary)).scheme_operators isa ClassifiedMACOperators
    wrong = partially_open_boundary_conditions(PartiallyOpenBoundaryData(bottom_opening=opening), long)
    @test occursin("left boundary condition of U", _po_message(
        () -> build_imex_context(long, wrong, models; numerics=_po_numerics(boundary))))
end

# ------------------------------------------------------------------------------
# Exact algebra
# ------------------------------------------------------------------------------

@testset "Pressure-driven channels: exact rank, solvability, divergence theorem and pressure datum" begin
    # The geometries that the scheme assembles, in exact arithmetic: a 6 x 3
    # channel [0, 2] x [0, 1] with an inlet and an outlet over the whole
    # height, and 4 x 4 cavities with partial openings in the sides x = 0 and
    # x = 1, some reaching a corner, with and without openings in the bottom
    # and top sides, and two openings sharing a corner.
    _, channel = _po_metrics(2.0, 1.0, 6, 3)
    _, cavity = _po_metrics(1.0, 1.0, 4, 4)
    cases = (
        (channel, 1 // 3, _pch_channel(2.0, 3)),
        (cavity, 1 // 4, PartiallyOpenBoundaryData(left_opening=BoundaryOpening((0.25, 0.75)))),
        (cavity, 1 // 4, PartiallyOpenBoundaryData(right_opening=BoundaryOpening((0.75, 1.0)),
                                                   bottom_opening=BoundaryOpening((0.0, 0.25)))),
        (cavity, 1 // 4, PartiallyOpenBoundaryData(left_opening=BoundaryOpening((0.0, 0.25)),
                                                   right_opening=BoundaryOpening([(0.0, 0.25), (0.5, 1.0)]),
                                                   top_opening=BoundaryOpening((0.25, 0.5)))),
        # Two openings meeting at the corner (0, 0): its vertex bounds two
        # pressure faces, and both tangential traces vanish there.
        (cavity, 1 // 4, PartiallyOpenBoundaryData(left_opening=BoundaryOpening((0.0, 0.5)),
                                                   bottom_opening=BoundaryOpening((0.0, 0.25)))),
    )
    for (metrics, h, boundary) in cases
        ops = _po_exact_operators(boundary, metrics, h)
        Nx, Ny = metrics.Nx, metrics.Ny
        nc = Nx * Ny
        D, H = Matrix(ops.D), Matrix(ops.H)
        M, W = Diagonal(ops.velocity_mass), Diagonal(ops.cell_volume)
        @test M * H == -transpose(D) * W
        @test _po_rank(D) == nc
        @test _po_rank(D * H) == nc
        nu = [1 + _PCHQ(mod(2i + 5j, 7), 6) for i in 1:Nx, j in 1:Ny]
        L = Matrix(build_classified_viscous_operator(ops, nu))
        for b in (_PCHQ(0), _PCHQ(1, 100), _PCHQ(10^6))
            @test _po_rank([I - b * L H; D zeros(_PCHQ, nc, nc)]) == ops.nfree + nc
        end
        G = [_PCHQ(mod(3i + j, 5) - 1, 7) for i in 1:Nx, j in 1:Ny]
        r = [_PCHQ(mod(5k, 9) - 4, 3) for k in 1:ops.nfree]
        b = _PCHQ(1, 10)
        K = [I - b * L H; D zeros(_PCHQ, nc, nc)]
        solution = K \ vcat(r, vec(G))
        u = solution[1:ops.nfree]
        @test D * u == vec(G)
        U, V = zeros(_PCHQ, Nx + 1, Ny), zeros(_PCHQ, Nx, Ny + 1)
        classified_velocity_arrays!(U, V, ops, u)
        flux = classified_boundary_velocity_flux(ops, U, V)
        @test flux.total == sum(ops.cell_volume .* vec(G))
        opened = [s for s in (:left, :right, :bottom, :top) if getfield(_PCH._classified_openings(boundary), s) !== nothing]
        @test sum(getfield(flux, s) for s in opened) == flux.total
        @test all(iszero(getfield(flux, s)) for s in (:left, :right, :bottom, :top) if !(s in opened))
        # The datum enters through the traction load only, and a shift by
        # kappa is H times the constant kappa: the pressure absorbs it.
        p_datum = [_PCHQ(k, 3) for k in eachindex(ops.pressure_faces)]
        kappa = _PCHQ(5, 2)
        load(p) = (e = zeros(_PCHQ, ops.nfree); e[ops.pressure_faces] .= classified_traction_load(ops, nu, G, p); e)
        shift = H * fill(kappa, nc)
        @test load(p_datum .+ kappa) .- load(p_datum) == shift
        @test count(!iszero, shift) == length(ops.pressure_faces)
        shifted = K \ vcat(r .+ shift, vec(G))
        @test shifted[1:ops.nfree] == u
        @test shifted[ops.nfree+1:end] == solution[ops.nfree+1:end] .+ kappa
    end
end

@testset "Pressure-driven channels: the discrete Poiseuille flow is an exact steady solution" begin
    # Channel [0, 2] x [0, 1] on 8 x 4 cells of width h = 1/4, viscosity
    # 1/20 and pressure drop 6/5: the continuous Poiseuille flow is
    # u = A y (1 - y) with A = dp/(2 nu Lx) = 6, p = dp (1 - x/Lx). The x-faces
    # carry U_j = A (y_j (1 - y_j) + h^2/4), the shift that makes the first
    # interior row nu (U_2 - 3 U_1)/h^2 of a no-slip wall exact; at a pressure
    # face the half-cell row has half the mass and the vertex weights h^2/2
    # and h^2/4, and the same difference. With V = 0, no growth and an
    # x-independent U, the convection vanishes in every row, and the steady
    # equations L u + E_Gamma = H p, D u = 0 hold exactly with the cell
    # pressure p_K = dp (1 - x_K/Lx).
    _, metrics = _po_metrics(2.0, 1.0, 8, 4)
    h = _PCHQ(1, 4)
    nu, dp, Lx = _PCHQ(1, 20), _PCHQ(6, 5), _PCHQ(2)
    A = dp / (2nu * Lx)
    @test A == 6
    ops = _po_exact_operators(_pch_channel(2.0, 4), metrics, 1 // 4)
    y = [(j - _PCHQ(1, 2)) * h for j in 1:4]
    x = [(i - _PCHQ(1, 2)) * h for i in 1:8]
    U = [A * (y[j] * (1 - y[j]) + h^2 / 4) for i in 1:9, j in 1:4]
    u = classified_velocity_vector(ops, U, zeros(_PCHQ, 8, 5))
    @test eltype(u) == _PCHQ
    @test iszero(ops.D * u)
    nus = fill(nu, 8, 4)
    L = build_classified_viscous_operator(ops, nus)
    datum = [ops.pressure_side[k] === :left ? dp : zero(_PCHQ) for k in eachindex(ops.pressure_faces)]
    E = zeros(_PCHQ, ops.nfree)
    E[ops.pressure_faces] .= classified_traction_load(ops, nus, zeros(_PCHQ, 8, 4), datum)
    p = [dp * (1 - x[i] / Lx) for i in 1:8, j in 1:4]
    @test L * u .+ E == ops.H * vec(p)
    # Signs. The gradient of p is -dp/Lx = -2 nu A, and L u = -2 nu A on every
    # x-row. On the interior rows H p is that gradient. On a pressure-face row
    # H p is the homogeneous gradient, with zero pressure on the face,
    # -s_f p_K/d_f, and the datum enters only through the affine load
    # E_f = -s_f p_f/d_f (s_f = -1 at x = 0, +1 at x = Lx; d_f = h/2): at the
    # inlet H p = 2 p_K/h and E_f = 2 dp/h, at the outlet H p = -2 p_K/h and
    # E_f = 0, and H p - E_f = -s_f (p_K - p_f)/d_f = -dp/Lx at both.
    Hp = ops.H * vec(p)
    Lu = L * u
    @test all(Lu[ops.xfree[i, j]] == -2nu * A == -dp / Lx for i in 1:9, j in 1:4)
    @test all(Hp[ops.xfree[i, j]] == -dp / Lx for i in 2:8, j in 1:4)
    @test all(Hp[ops.xfree[1, j]] == 2p[1, j] / h && E[ops.xfree[1, j]] == 2dp / h for j in 1:4)
    @test all(Hp[ops.xfree[9, j]] == -2p[8, j] / h == -dp / Lx && iszero(E[ops.xfree[9, j]]) for j in 1:4)
    @test all(Hp[ops.xfree[i, j]] - E[ops.xfree[i, j]] == -dp / Lx for i in (1, 9), j in 1:4)
    # The interior rows and the pressure-face rows next to a wall.
    @test Lu[ops.xfree[3, 1]] == nu * (U[3, 2] - 3U[3, 1]) / h^2
    @test Lu[ops.xfree[1, 1]] == nu * (U[1, 2] - 3U[1, 1]) / h^2
    @test Lu[ops.xfree[9, 4]] == nu * (U[9, 3] - 3U[9, 4]) / h^2
    # The discrete solution exceeds the continuous one by A h^2/4 everywhere;
    # with the midpoint sum h sum_j y_j (1 - y_j) = 1/6 + h^2/12, the discrete
    # flux is A (1/6 + h^2/3) = 1 + 2h^2 for A = 6.
    @test all(U[1, j] - A * y[j] * (1 - y[j]) == A * h^2 / 4 for j in 1:4)
    @test sum(U[1, :]) * h == 1 + 2h^2
end

# ------------------------------------------------------------------------------
# Rows of the pressure faces and donors of the transport
# ------------------------------------------------------------------------------

@testset "Pressure-driven channels: the explicit rows of the pressure faces in the sides x = 0 and x = Lx" begin
    N = 8
    h = 1 / N
    d = h / 2
    grid, metrics = _po_metrics(1.0, 1.0, N, N)
    models = _po_models(h; body_force=ConstantBodyForce(0.05, -0.02))
    pressure(y, t) = 0.3 * sin(2pi * y) + t
    boundary = PartiallyOpenBoundaryData(
        left_opening=BoundaryOpening((0.25, 0.5); pressure=pressure, resource_inflow=0.7),
        right_opening=BoundaryOpening((0.5, 0.875); pressure=(y, t) -> -pressure(y, t), phi_inflow=0.2),
        bottom_velocity=(x, t) -> 0.4 * x * (1 - x), top_velocity=-0.3,
    )
    context = _po_context(metrics, models, boundary)
    ops = context.scheme_operators
    state = _po_disk_state(grid)
    state.U[1, 3:4] .= [0.2, -0.1]
    state.U[N + 1, 5:7] .= [0.3, -0.2, 0.1]
    p = [0.2 * sin(pi * x) * y for x in grid.x_p, y in grid.y_p]
    q = [0.1 * cos(pi * y) * x for x in grid.x_p, y in grid.y_p]
    t = 0.3
    F = _PCH._pc_freeze(state.phi, p, q, state.resource, state.U, state.V, t, context)
    @test any(!iszero, F.G)
    Txx, Tyy, Txy = _PCH._pc_cell_stress(state.phi, p, q, F.G, F.nu, models.elastic_stress)
    nuG = F.nu .* F.G
    U = state.U
    # Literal rows (interior rows of the side, uniform grid): for the side
    # x = 0, outward normal -x,
    #   (u_f^2 - ubar_K^2)/d + G_K u_f + (T_xx,2 - T_xx,1)/h + dTxy/dy + f_x
    #     + (p_f - 2 EX(nu G))/d,
    # and for the side x = Lx, outward normal +x,
    #   -(u_f^2 - ubar_K^2)/d + G_K u_f + (T_xx,N - T_xx,N-1)/h + dTxy/dy + f_x
    #     + (2 EX(nu G) - p_f)/d,
    # with EX the linear extrapolation to the face and dTxy/dy the centred
    # difference of the extrapolated shear stress along the side.
    ex_left(z, j) = (3z[1, j] - z[2, j]) / 2
    ex_right(z, j) = (3z[N, j] - z[N - 1, j]) / 2
    checked = 0
    for k in eachindex(ops.pressure_faces)
        K = ops.pressure_cell[k]
        j = (K - mod1(K, N)) ÷ N + 1
        y = (j - 0.5) * h
        row = ops.pressure_faces[k]
        @test F.viscous_load[row] == 0
        if ops.pressure_side[k] === :left
            uf, ubar = U[1, j], (U[1, j] + U[2, j]) / 2
            shear = (ex_left(Txy, j + 1) - ex_left(Txy, j - 1)) / (2h)
            literal = (uf^2 - ubar^2) / d + F.G[1, j] * uf + (Txx[2, j] - Txx[1, j]) / h + shear + 0.05 +
                      (pressure(y, t) - 2 * ex_left(nuG, j)) / d
        else
            uf, ubar = U[N + 1, j], (U[N, j] + U[N + 1, j]) / 2
            shear = (ex_right(Txy, j + 1) - ex_right(Txy, j - 1)) / (2h)
            literal = -(uf^2 - ubar^2) / d + F.G[N, j] * uf + (Txx[N, j] - Txx[N - 1, j]) / h + shear + 0.05 +
                      (2 * ex_right(nuG, j) + pressure(y, t)) / d
        end
        @test F.E[row] ≈ literal rtol=1e-13
        checked += 1
    end
    @test checked == 5
    @test iszero(U[1, [1, 2, 5, 6, 7, 8]]) && iszero(U[N + 1, [1, 2, 3, 4, 8]])
end

@testset "Pressure-driven channels: donors of the indicator, the log tensor and the resource" begin
    # A channel whose inlet and outlet each have faces with inflow and faces
    # with outflow. The inflow data of an opening enter exactly the cells of
    # its inflow faces, through the first-order upwind donor u_f b_in: the
    # change of the data by delta changes the rate of the cell by
    # |u_f| delta h / W_K (the log tensor and the indicator, with
    # indicator data 0 and 1 to remove the sharpening term), or the resource
    # load by |u_f| h delta; the outflow faces and every other cell are
    # unchanged.
    Ny = 4
    Nx = 4Ny
    h = 1 / Ny
    grid, metrics = _po_metrics(4.0, 1.0, Nx, Ny)
    models = _po_models(h)
    function freeze(phi_in, sigma_in, c_in, c_out)
        boundary = _pch_channel(4.0, Ny; inlet=1.0, phi_inflow=phi_in, sigma_inflow=sigma_in,
                                resource_inflow=c_in, outlet_resource=c_out)
        context = _po_context(metrics, models, boundary)
        state = _pch_colony_state(grid)
        state.U[1, :] .= [0.4, -0.3, 0.5, 0.2]                    # inflow, outflow, inflow, inflow
        state.U[Nx + 1, :] .= [0.6, -0.2, 0.3, -0.4]              # outflow, inflow, outflow, inflow
        p = [0.1 * sin(pi * x / 4) * y for x in grid.x_p, y in grid.y_p]
        q = [0.05 * cos(pi * y) * x / 4 for x in grid.x_p, y in grid.y_p]
        F = _PCH._pc_freeze(state.phi, p, q, state.resource, state.U, state.V, 0.0, context)
        return (F=F, U=state.U)
    end
    sigma0 = (xx = 1.0, yy = 1.0, xy = 0.0)
    sigma1 = _po_sigma(0.3, -0.2)
    a = freeze(0.0, sigma0, 0.5, 1.0)
    b = freeze(1.0, sigma1, 0.9, 0.3)
    U = a.U
    inflow_left = [j for j in 1:Ny if U[1, j] > 0]
    inflow_right = [j for j in 1:Ny if U[Nx + 1, j] < 0]
    @test inflow_left == [1, 3, 4] && inflow_right == [2, 4]
    W = h^2
    expected_R = zeros(Nx, Ny)
    expected_p, expected_q = zeros(Nx, Ny), zeros(Nx, Ny)
    expected_s = zeros(Nx, Ny)
    for j in inflow_left
        expected_R[1, j] = abs(U[1, j]) * h / W
        expected_p[1, j] = abs(U[1, j]) * 0.3 * h / W
        expected_q[1, j] = abs(U[1, j]) * -0.2 * h / W
        expected_s[1, j] = abs(U[1, j]) * h * 0.4
    end
    for j in inflow_right
        expected_s[Nx, j] = abs(U[Nx + 1, j]) * h * -0.7
    end
    @test maximum(abs, (b.F.R .- a.F.R) .- expected_R) <= 1e-13
    @test maximum(abs, (b.F.Jp .- a.F.Jp) .- expected_p) <= 1e-13
    @test maximum(abs, (b.F.Jq .- a.F.Jq) .- expected_q) <= 1e-13
    @test maximum(abs, (b.F.s .- a.F.s) .- vec(expected_s)) <= 1e-13
    # The resource operator does not depend on the inflow data; it is
    # Metzler with nonpositive column sums.
    @test b.F.A == a.F.A
    A = Matrix(a.F.A)
    @test all(A[i, j] >= 0 for i in axes(A, 1), j in axes(A, 2) if i != j)
    @test all(sum(A; dims=1) .<= 1e-15)
    # The indicator fluxes of the opening faces from the scheme's conditions:
    # u_f b_in on the inflow faces (b_in = 0 or 1), the interior UWCDI flux
    # on the outflow faces.
    fx, _ = _uwcdi_fluxes(models.phase_field_method, U, zeros(Nx, Ny + 1), _pch_colony_state(grid).phi, metrics,
                          b.F.bc_phi)
    @test all(fx[1, j] == U[1, j] for j in inflow_left)
    @test all(fx[Nx + 1, j] == 0 for j in inflow_right)
end

# ------------------------------------------------------------------------------
# Transposition: openings in the sides x = 0 and x = Lx against openings in
# the bottom and top sides
# ------------------------------------------------------------------------------

@testset "Pressure-driven channels: transposition of a domain with openings in the bottom and top sides" begin
    # Domain A: [0, 1.5] x [0, 1] on 12 x 8 cells, openings in the bottom and
    # top sides (one with two intervals, one reaching a corner), moving walls,
    # Dirichlet resource sides, a resource source, a body force and growth.
    # Domain B: its image under (x, y) -> (y, x), on [0, 1] x [0, 1.5] with
    # 8 x 12 cells, where the openings lie in the sides x = 0 and x = 1. The
    # map takes U to V, sigma_xx to sigma_yy, the log component p to -p, the
    # data of the side y = 0 to those of x = 0, and y = Ly to x = Lx. The
    # trajectory of B must be the transposed trajectory of A: step sizes,
    # rejections and theta equal, fields to rounding.
    h = 1 / 8
    pA(s, t) = 0.3 * sin(2pi * s) + t
    pB(s, t) = -0.2 + 0.1 * cos(pi * s) - t
    sig = _po_sigma(0.05, -0.03)
    sigT = (xx = sig.yy, yy = sig.xx, xy = sig.xy)
    first_opening(sigma) = BoundaryOpening((0.25, 0.75); pressure=pA, phi_inflow=0.3, sigma_inflow=sigma,
                                           resource_inflow=0.7)
    second_opening() = BoundaryOpening([(0.0, 0.25), (1.0, 1.375)]; pressure=pB, phi_inflow=(s, t) -> 0.1 + 0.1s,
                                       resource_inflow=0.4)
    wall(s, t) = 0.4 * s * (1 - s) * (1 + t)
    sliding(s, t) = (0.25 <= s <= 0.75) ? 0.0 : 0.2 * (s - 0.25) * (s - 0.75)
    A = PartiallyOpenBoundaryData(bottom_opening=first_opening(sig), top_opening=second_opening(),
                                  left_velocity=wall, right_velocity=-0.3, bottom_velocity=sliding,
                                  resource_left=Dirichlet(0.9), resource_top=Dirichlet((s, t) -> 0.5 + 0.2s),
                                  resource_source=(x, y, t) -> 0.1 * y + 0.05x)
    B = PartiallyOpenBoundaryData(left_opening=first_opening(sigT), right_opening=second_opening(),
                                  bottom_velocity=wall, top_velocity=-0.3, left_velocity=sliding,
                                  resource_bottom=Dirichlet(0.9), resource_right=Dirichlet((s, t) -> 0.5 + 0.2s),
                                  resource_source=(x, y, t) -> 0.1 * x + 0.05y)
    gA, mA = _po_metrics(1.5, 1.0, 12, 8)
    _, mB = _po_metrics(1.0, 1.5, 8, 12)
    cA = _po_context(mA, _po_models(h; body_force=ConstantBodyForce(0.05, -0.02)), A)
    cB = _po_context(mB, _po_models(h; body_force=ConstantBodyForce(-0.02, 0.05)), B)
    phi = [0.5 + 0.45 * tanh((0.25 - hypot(x - 0.7, y - 0.45)) / 0.06) for x in gA.x_p, y in gA.y_p]
    c = [1.0 + 0.3 * cos(pi * x) * y for x in gA.x_p, y in gA.y_p]
    p = [0.2 * sin(pi * x) * y for x in gA.x_p, y in gA.y_p]
    q = [0.1 * cos(pi * y) * x for x in gA.x_p, y in gA.y_p]
    sxx, syy, sxy = similar(p), similar(p), similar(p)
    sigma_from_psi!(sxx, syy, sxy, p, q)
    U = [0.3 * sin(pi * x / 1.5) * cos(pi * y) for x in gA.x_u, y in gA.y_p]
    U[1, :] .= 0
    U[end, :] .= 0
    V = [0.2 * cos(pi * x) for x in gA.x_p, y in gA.y_v]
    transpose_state(s) = FSIState(permutedims(s.V), permutedims(s.U), permutedims(s.phi), permutedims(s.resource),
                                  permutedims(s.sigma_yy), permutedims(s.sigma_xx), permutedims(s.sigma_xy))
    deviation(a, b) = maximum(maximum(abs, x .- y) for (x, y) in zip(_po_fields(transpose_state(a)), _po_fields(b)))
    sa = FSIState(U, V, phi, c, sxx, syy, sxy)
    sb = transpose_state(sa)
    wa, wb = allocate_imex_workspace(mA), allocate_imex_workspace(mB)
    make_velocity_compatible!(sa, cA, wa)
    make_velocity_compatible!(sb, cB, wb)
    @test deviation(sa, sb) <= 1e-13
    t = 0.0
    rejected, stiff = 0, 0
    for n in 1:12
        dt = n == 5 ? 0.5 : 0.02
        ra, ka, na = integrate_step_admissible!(sa, t, dt, cA, wa)
        rb, kb, nb = integrate_step_admissible!(sb, t, dt, cB, wb)
        @test ka == kb && na == nb
        @test abs(ra.theta - rb.theta) <= 1e-14
        for name in (:mixture_outflow, :growth_production, :phase_outflow, :resource_advective_outflow,
                     :resource_diffusive_wall, :resource_diffusive_outlet, :resource_source)
            @test all(abs.(getfield(ra.ledger, name) .- getfield(rb.ledger, name)) .<= 1e-13)
        end
        @test deviation(sa, sb) <= 1e-13
        rejected += na
        stiff += ra.theta > 0.5
        t += ka
    end
    @test rejected > 0 && stiff > 0
    @test maximum(abs, permutedims(diagnostic_pressure(sa, t, cA, wa)) .- diagnostic_pressure(sb, t, cB, wb)) <= 1e-13
    @test maximum(abs, permutedims(wa.predictor_corrector.psi_p) .+ wb.predictor_corrector.psi_p) <= 1e-13
    @test maximum(abs, permutedims(wa.predictor_corrector.psi_q) .- wb.predictor_corrector.psi_q) <= 1e-13
    fa = classified_boundary_velocity_flux(cA.scheme_operators, sa.U, sa.V)
    fb = classified_boundary_velocity_flux(cB.scheme_operators, sb.U, sb.V)
    @test abs(fa.bottom - fb.left) <= 1e-14 && abs(fa.top - fb.right) <= 1e-14
    @test fa.bottom != 0 && fa.top != 0
end

# ------------------------------------------------------------------------------
# The Poiseuille control
# ------------------------------------------------------------------------------

@testset "Pressure-driven channels: the Poiseuille control" begin
    # Channel [0, 4] x [0, 1], Nx = 4 Ny, viscosity 0.05, pressure drop 2.4,
    # an empty channel (phi = 0, no growth): the continuous solution is
    # u = 6 y (1 - y), mean velocity 1, p = 2.4 (1 - x/4). The scheme keeps
    # the discrete solution U_j = 6 (y_j (1 - y_j) + h^2/4), V = 0 steady to
    # rounding; its distance to the continuous profile is exactly
    # 6 h^2/4 = 1.5 h^2, its flux 1 + 2h^2, and the diagnostic pressure is
    # the linear continuous pressure.
    nu, Lx, dp = 0.05, 4.0, 2.4
    A = dp / (2nu * Lx)
    for Ny in (8, 16, 32)
        Nx = 4Ny
        h = 1 / Ny
        grid, metrics = _po_metrics(Lx, 1.0, Nx, Ny)
        models = _po_models(h; growth=NoGrowth(), viscosity=ConstantViscosity(nu))
        context = _po_context(metrics, models, _pch_channel(Lx, Ny; inlet=dp))
        work = allocate_imex_workspace(metrics)
        discrete = [A * (y * (1 - y) + h^2 / 4) for x in grid.x_u, y in grid.y_p]
        state = FSIState(copy(discrete), zeros(Nx, Ny + 1), zeros(Nx, Ny), ones(Nx, Ny), ones(Nx, Ny), ones(Nx, Ny),
                         zeros(Nx, Ny))
        make_velocity_compatible!(state, context, work)
        t = 0.0
        for n in 1:10
            integrate_step!(state, t, 0.2h, context, work)
            t += 0.2h
        end
        @test maximum(abs, state.U .- discrete) <= 1e-10
        @test maximum(abs, state.V) <= 1e-10
        pressure = diagnostic_pressure(state, t, context, work)
        @test maximum(abs, pressure .- [dp * (1 - x / Lx) for x in grid.x_p, y in grid.y_p]) <= 1e-10
        continuous = [A * y * (1 - y) for x in grid.x_u, y in grid.y_p]
        @test maximum(abs, state.U .- continuous) ≈ 1.5h^2 rtol=1e-9
        flux = classified_boundary_velocity_flux(context.scheme_operators, state.U, state.V)
        @test flux.right ≈ 1 + 2h^2 rtol=1e-11
        @test flux.left ≈ -flux.right rtol=1e-11
    end
end

# ------------------------------------------------------------------------------
# A growing channel: balances, bounds, datum, initialization and rejection
# ------------------------------------------------------------------------------

@testset "Pressure-driven channels: balances and bounds with simultaneous inflow and outflow" begin
    # Two colonies attached to the walls of a channel [0, 4] x [0, 1] grow
    # under a pressure drop; the resource enters through the inlet, by
    # advection (c_in = 1) and by diffusion (Dirichlet c_D = 1 on the side
    # x = 0), and the outlet pressure varies along the outlet so that part of
    # the outlet has backflow, which carries the outlet's data (c = 1, an
    # empty, unstrained fluid).
    Ny = 8
    Nx = 4Ny
    h = 1 / Ny
    grid, metrics = _po_metrics(4.0, 1.0, Nx, Ny)
    models = _po_models(h; growth=SaturatingResourceGrowth(0.5, 1.0))
    boundary = _pch_channel(4.0, Ny; inlet=0.3, outlet=(y, t) -> 0.6 * (y - 0.5), resource_left=Dirichlet(1.0))
    context = _po_context(metrics, models, boundary)
    work = allocate_imex_workspace(metrics)
    state = _pch_colony_state(grid; speed=0.2)
    make_velocity_compatible!(state, context, work)
    t = 0.0
    inflow, outflow, backflow = 0, 0, 0
    while t < 0.4 - 1e-12
        report, dt, _ = integrate_step_admissible!(state, t, min(0.05, 0.4 - t), context, work)
        t += dt
        inflow += count(>(0), state.U[1, :])
        outflow += count(>(0), state.U[Nx + 1, :])
        backflow += count(<(0), state.U[Nx + 1, :])
        ledger = report.ledger
        for j in 1:3
            @test abs(ledger.mixture_outflow[j] - ledger.growth_production[j]) <=
                  1e-13 * max(1, abs(ledger.growth_production[j]))
        end
        @test report.constraint_linf <= 1e-12 && report.provisional_constraint_linf <= 1e-12
        @test iszero(state.V[:, 1]) && iszero(state.V[:, Ny + 1])
        @test abs(report.phase_balance_defect) <= 1e-14
        @test abs(report.complement_balance_defect) <= 1e-14
        @test abs(report.resource_balance_defect) <= 1e-14
        w = ledger.weights
        recomposed = ledger.resource_integral[2] - ledger.resource_integral[1] - dt * sum(
            w[j] * (ledger.resource_source[j] - ledger.consumption[j] - ledger.resource_advective_outflow[j] -
                    ledger.resource_diffusive_wall[j] - ledger.resource_diffusive_outlet[j]) for j in 1:2)
        @test abs(recomposed) <= 1e-14
        # The Dirichlet side x = 0 is the inlet itself: its diffusive transfer
        # is through opening faces, none through walls.
        @test !iszero(ledger.resource_diffusive_outlet[1]) && iszero(ledger.resource_diffusive_wall[1])
        @test 0 <= report.minimum_phi && report.maximum_phi <= 1
        @test report.minimum_resource >= 0 && report.non_spd_cells == 0
        @test report.maximum_abs_sigma_determinant_error <= 1e-12
    end
    @test inflow > 0 && outflow > 0 && backflow > 0
end

@testset "Pressure-driven channels: the pressure is unique and follows the datum" begin
    Ny = 8
    Nx = 4Ny
    grid, metrics = _po_metrics(4.0, 1.0, Nx, Ny)
    models = _po_models(1 / Ny)
    runs = map((0.0, 2.5)) do shift
        boundary = _pch_channel(4.0, Ny; inlet=(y, t) -> 0.3 + t + shift, outlet=(y, t) -> 0.1 * sin(pi * y) + shift)
        context = _po_context(metrics, models, boundary)
        work = allocate_imex_workspace(metrics)
        state = _pch_colony_state(grid; speed=0.2)
        make_velocity_compatible!(state, context, work)
        reports = [integrate_step!(state, 0.02(n - 1), 0.02, context, work) for n in 1:8]
        (state=state, reports=reports, pressure=diagnostic_pressure(state, 0.16, context, work))
    end
    a, b = runs
    @test !haskey(a.reports[1].ledger, :gauge_multiplier)
    @test maximum(abs, b.pressure .- a.pressure .- 2.5) <= 1e-12
    @test maximum(abs, a.state.U .- b.state.U) <= 1e-12 && maximum(abs, a.state.V .- b.state.V) <= 1e-12
    @test maximum(abs, a.state.phi .- b.state.phi) <= 1e-12
    @test maximum(abs, a.state.resource .- b.state.resource) <= 1e-12
end

@testset "Pressure-driven channels: compatible initialization, rejection, retry and atomic commit" begin
    Ny = 8
    Nx = 4Ny
    grid, metrics = _po_metrics(4.0, 1.0, Nx, Ny)
    models = _po_models(1 / Ny; growth=SaturatingResourceGrowth(0.5, 1.0))
    context = _po_context(metrics, models, _pch_channel(4.0, Ny; inlet=0.5))
    ops = context.scheme_operators
    work = allocate_imex_workspace(metrics)
    state = _pch_colony_state(grid)
    state.U .+= [0.1 * sin(pi * x) for x in grid.x_u, y in grid.y_p]
    G = _PCH._pc_growth(state.phi, state.resource, context)
    @test maximum(abs, ops.D * classified_velocity_vector(ops, state.U, state.V) .- vec(G)) > 0.01
    result = make_velocity_compatible!(state, context, work)
    @test result.constraint_linf <= 1e-12                          # rounding; measured 1.4e-13 on 32 x 8 cells
    flux = classified_boundary_velocity_flux(ops, state.U, state.V)
    @test flux.left + flux.right ≈ sum(ops.cell_volume .* vec(G)) rtol=1e-12
    @test flux.bottom == 0 && flux.top == 0
    # A step beyond the Courant limit is refused before anything is written;
    # the retry with the halved step equals a direct step of that size.
    integrate_step!(state, 0.0, 1e-3, context, work)
    reference = _po_copy(state)
    cache = _po_cache(work)
    rate = transport_cfl_number(state.U, state.V, 1.0, metrics)
    err = try integrate_step!(state, 1e-3, 2 / rate, context, work); nothing catch e; e end
    @test err isa InadmissibleTimeStep && err.stage == 1
    @test _po_same(state, reference) && _po_cache(work) == cache
    direct_work = deepcopy(work)
    report, dt_taken, rejections = integrate_step_admissible!(state, 1e-3, 1.9 / rate, context, work)
    @test rejections >= 1
    direct = _po_copy(reference)
    direct_report = integrate_step!(direct, 1e-3, dt_taken, context, direct_work)
    @test _po_same(direct, state) && isequal(direct_report.ledger, report.ledger)
    # A pressure drop that accelerates the flow beyond the Courant limit
    # within the step: the provisional velocity is refused (stage 2).
    fast = _po_context(metrics, models, _pch_channel(4.0, Ny; inlet=500.0))
    fast_work = allocate_imex_workspace(metrics)
    rest = _pch_colony_state(grid; speed=0.0)
    make_velocity_compatible!(rest, fast, fast_work)
    rest_reference = _po_copy(rest)
    err = try integrate_step!(rest, 0.0, 0.05, fast, fast_work); nothing catch e; e end
    @test err isa InadmissibleTimeStep && err.stage == 2 && err.cfl > 1
    @test _po_same(rest, rest_reference)
    report, dt_taken, rejections = integrate_step_admissible!(rest, 0.0, 0.05, fast, fast_work)
    @test rejections >= 1 && report.provisional_transport_cfl <= 1
end

# ------------------------------------------------------------------------------
# Fixed-grid temporal order
# ------------------------------------------------------------------------------

@testset "Pressure-driven channels: second order in time with growth and simultaneous inflow and outflow" begin
    # Channel [0, 2] x [0, 1] on 8 x 4 cells with an inlet and an outlet over
    # the whole height, time-dependent pressure data, inflow data, a
    # time-dependent Dirichlet resource datum at the inlet, growth and a
    # moving top wall, against the RK4 solution of the reduced system. As in
    # the partially open cavity, the fixture has no join along its
    # trajectories (no face velocity changes sign, no Koren limiter face
    # changes branch): the inflow profile is parabolic and the log tensor
    # has slopes large enough for the kinematic source not to move a limiter
    # branch. (With a plug inflow profile the wall shear moves 176
    # limiter-branch face-steps of the log tensor along the 32-step run, and
    # the state ratios are 4.61 and 4.12.)
    Nx, Ny = 8, 4
    h = 1 / Ny
    grid, metrics = _po_metrics(2.0, 1.0, Nx, Ny)
    boundary = _pch_channel(2.0, Ny; inlet=(y, t) -> 0.4 + 0.05 * sin(2pi * y) + 0.5t,
                            outlet=(y, t) -> 0.02 * cos(pi * y), phi_inflow=0.25,
                            sigma_inflow=_po_sigma(0.04, -0.03), resource_inflow=0.8,
                            top_velocity=(x, t) -> 0.5 * x^2 * (2 - x)^2 * (0.5 + sin(5t)),
                            resource_left=Dirichlet((y, t) -> 0.9 + 0.1t))
    models = FSIModels(growth_source=SaturatingResourceGrowth(1.0, 1.0),
                       resource_consumption=SaturatingResourceConsumption(0.7, 1.0),
                       viscosity=ConstantViscosity(0.04), diffusivity=ConstantDiffusivity(0.06),
                       elastic_stress=LinearInternalTensorStress(1.0),
                       phase_field_method=PirozzoliUWCDIPhaseField(1 / h; delta_normal=0.01))
    s = 3 / Ny
    phi0 = [0.32 + 0.015s * (i - 1) + 0.04s * (j - 1) for i in 1:Nx, j in 1:Ny]
    p0 = [0.09 + 0.13s * (i - 1) - 0.08s * (j - 1) for i in 1:Nx, j in 1:Ny]
    q0 = [-0.06 + 0.07s * (j - 1) + 0.12s * (i - 1) for i in 1:Nx, j in 1:Ny]
    c0 = [0.5 + 0.055s * (i - 1) + 0.045s * (j - 1) for i in 1:Nx, j in 1:Ny]
    Ug = [2 * y * (1 - y) + 0.1 * sin(pi * x / 2) * cos(pi * y) for x in grid.x_u, y in grid.y_p]
    Vg = [-0.1 * cos(pi * x / 2) * sin(pi * y) for x in grid.x_p, y in grid.y_v]
    r = _po_order_core((grid=grid, metrics=metrics, boundary=boundary, models=models, phi0=phi0, p0=p0, q0=q0,
                        c0=c0, Ug=Ug, Vg=Vg, nu=0.04); T=0.02, counts=(8, 16, 32), substeps=512)
    @test r.lift_defect <= 1e-12
    @test r.smooth
    @test all(==(0.5), r.thetas)
    @test maximum(r.constraints) <= 1e-13
    @test all(3.9 .< r.state[1:2] ./ r.state[2:3] .< 4.1)
    @test all(3.9 .< r.pressure[1:2] ./ r.pressure[2:3] .< 4.1)
    for k in 7:9                     # exp(Psi), the elastic stress, the cell stress
        e = [c[k] for c in r.components]
        @test all(3.9 .< e[1:2] ./ e[2:3] .< 4.1)
    end
    @test r.state[3] > 1e3 * eps()
    @test 0 < r.reference_change <= 1e-3 * r.state[3]
end

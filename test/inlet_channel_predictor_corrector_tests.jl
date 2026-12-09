using Test
using LinearAlgebra
using SparseArrays
using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.LogStructureTensor

# The predictor-corrector on partially open domains with inlets: faces with a
# prescribed, possibly time-dependent normal velocity b(t), whose stages
# solve D u + D_P b(t^{n+1}) = G, in particular a channel with an inlet at
# x = 0 and an outlet (pressure faces) at x = Lx. The checks cover the inlet
# data and the configuration gate, the face means and signs of the
# prescribed vector, exact algebra (solvability, the divergence theorem with
# inlet faces, and the discrete Poiseuille flow with a prescribed inlet as an
# exact steady solution), the viscous rows next to an inlet, the Poiseuille
# control, the diagnostic pressure against the differentiated constraint,
# balances and bounds with a time-dependent inlet and backflow, the pressure
# datum, atomic rejection with time-dependent data, equivalence of inlets in
# the bottom side and in the side x = 0 under the transposition
# (x, y) -> (y, x), and second order in time on a fixed grid. The helpers
# `_po_*` and `_pch_colony_state` are those of
# partially_open_predictor_corrector_tests.jl and
# pressure_channel_predictor_corrector_tests.jl, included before this file.

const _ICH = EulerianFSI.TimeIntegrationIMEX
const _ICHQ = Rational{BigInt}

# A channel [0, Lx] x [0, 1] with an inlet on `interval` of the side x = 0
# and an outlet over the whole side x = Lx.
function _ich_channel(; velocity=1.0, acceleration=nothing, outlet=0.0, phi_inflow=0.0,
                      sigma_inflow=(xx = 1.0, yy = 1.0, xy = 0.0), resource_inflow=1.0, outlet_resource=1.0,
                      interval=(0.0, 1.0), kwargs...)
    return PartiallyOpenBoundaryData(
        left_opening=BoundaryInlet(interval; velocity=velocity, acceleration=acceleration, phi_inflow=phi_inflow,
                                   sigma_inflow=sigma_inflow, resource_inflow=resource_inflow),
        right_opening=BoundaryOpening((0.0, 1.0); pressure=outlet, resource_inflow=outlet_resource);
        kwargs...,
    )
end

# A time-dependent parabolic inflow and its time derivative.
_ich_inflow(scale) = (y, t) -> scale * 4 * y * (1 - y) * (1 + 0.5 * sin(5t))
_ich_inflow_rate(scale) = (y, t) -> scale * 4 * y * (1 - y) * 2.5 * cos(5t)

# Positions of the inlet faces of a side in the prescribed vector.
function _ich_inlet_indices(ops, side)
    g = ops.geometry
    Nx, Ny = g.Nx, g.Ny
    faces = findall(==(:inlet), getproperty(g, side))
    return [side === :left ? ops.xprescribed[1, f] : side === :right ? ops.xprescribed[Nx + 1, f] :
            side === :bottom ? ops.yprescribed[f, 1] : ops.yprescribed[f, Ny + 1] for f in faces]
end

# ------------------------------------------------------------------------------
# Data and configuration
# ------------------------------------------------------------------------------

@testset "Velocity inlets: inlet data, the configuration gate and the derived boundary conditions" begin
    # Steady data need no acceleration; time-dependent data need it, and it
    # is never approximated.
    @test BoundaryInlet((0.0, 1.0); velocity=1.0).acceleration == 0.0
    @test BoundaryInlet((0.0, 0.5); velocity=[1.0, 2.0], acceleration=[0.0, 0.0]).acceleration == 0.0
    @test occursin("must be nothing or zero", _po_message(() -> BoundaryInlet((0.0, 1.0); velocity=1.0, acceleration=0.5)))
    @test occursin("needs its time derivative", _po_message(() -> BoundaryInlet((0.0, 1.0); velocity=(y, t) -> y)))
    @test BoundaryInlet((0.0, 1.0); velocity=(y, t) -> y, acceleration=0.0) isa BoundaryInlet
    @test _po_refused(() -> BoundaryInlet((0.5, 0.25); velocity=1.0))
    @test _po_refused(() -> BoundaryInlet((0.0, 1.0); velocity=NaN))
    @test _po_refused(() -> BoundaryInlet((0.0, 1.0); velocity=1.0, phi_inflow=1.5))
    @test _po_refused(() -> BoundaryInlet((0.0, 1.0); velocity=1.0, resource_inflow=-0.1))
    # An inlet alone does not determine the pressure.
    @test occursin("at least one BoundaryOpening", _po_message(
        () -> PartiallyOpenBoundaryData(left_opening=BoundaryInlet((0.0, 1.0); velocity=1.0))))
    @test occursin("a BoundaryInlet or nothing", _po_message(() -> PartiallyOpenBoundaryData(left_opening=1.0)))

    h = 1 / 8
    models = _po_models(h)
    build(m, boundary) = build_imex_context(m, models; numerics=_po_numerics(boundary))
    _, long = _po_metrics(4.0, 1.0, 32, 8)
    _, cavity = _po_metrics(1.0, 1.0, 8, 8)
    _, channel = _po_metrics(1.0, 1.0, 8, 8; periodic_x=true)
    ops = build(long, _ich_channel()).scheme_operators
    @test all(==(:inlet), ops.geometry.left) && all(==(:pressure), ops.geometry.right)
    @test ops.nprescribed == 8 + 2 * 32 && length(ops.pressure_faces) == 8
    # A partial inlet with walls above and below; the tangential velocity of
    # the side need not vanish on the inlet.
    partial = PartiallyOpenBoundaryData(left_opening=BoundaryInlet((0.25, 0.75); velocity=1.0),
                                        top_opening=BoundaryOpening((0.25, 0.5)), left_velocity=0.3)
    @test build(cavity, partial).scheme_operators.geometry.left == vcat(fill(:wall, 2), fill(:inlet, 4), fill(:wall, 2))
    # An inlet in the bottom side of a channel periodic in x; none in a
    # periodic side.
    periodic = PartiallyOpenBoundaryData(bottom_opening=BoundaryInlet((0.25, 0.5); velocity=0.2),
                                         top_opening=BoundaryOpening((0.0, 1.0)))
    @test build(channel, periodic).scheme_operators.geometry.bottom[3:4] == [:inlet, :inlet]
    @test occursin("cannot have an opening", _po_message(() -> build(channel, PartiallyOpenBoundaryData(
        left_opening=BoundaryInlet((0.0, 1.0); velocity=1.0), top_opening=BoundaryOpening((0.0, 1.0))))))
    # Vector data have one value per face of the inlet; endpoints on grid lines.
    @test_throws DimensionMismatch build(cavity, PartiallyOpenBoundaryData(
        left_opening=BoundaryInlet((0.25, 0.75); velocity=[1.0, 2.0]), top_opening=BoundaryOpening((0.25, 0.5))))
    @test occursin("grid lines", _po_message(() -> build(cavity, PartiallyOpenBoundaryData(
        left_opening=BoundaryInlet((0.3, 0.75); velocity=1.0), top_opening=BoundaryOpening((0.25, 0.5))))))

    # Derived boundary conditions of an inlet side: both velocity components
    # scheme-owned, the transported fields open to inflow, no pressure datum.
    bcs = partially_open_boundary_conditions(_ich_channel(), long)
    @test bcs.U.left === Dirichlet(nothing) && bcs.V.left === Dirichlet(nothing)
    @test bcs.correction.left === Neumann(0.0) && bcs.correction.right === Dirichlet(nothing)
    for field in (bcs.phi, bcs.resource, bcs.sigma.xx, bcs.sigma.xy)
        @test field.left === AdvectiveOutflow(nothing)
    end
    @test bcs.U.right === AdvectiveOutflow(nothing)
    @test build_imex_context(long, bcs, models; numerics=_po_numerics(_ich_channel())) isa IMEXContext
    wrong = partially_open_boundary_conditions(_pch_channel(4.0, 8), long)
    @test occursin("left boundary condition of U", _po_message(
        () -> build_imex_context(long, wrong, models; numerics=_po_numerics(_ich_channel()))))
end

@testset "Velocity inlets: face means, signs and time derivative of the prescribed vector" begin
    # Inlets in three sides of a cavity with an opening in the fourth. A
    # callable is averaged over each face by the four-point Gauss-Legendre
    # rule (exact for degree 7), a vector is taken as the face means, and the
    # face value is v_in on the sides x = 0 and y = 0 and -v_in on x = Lx.
    _, cavity = _po_metrics(1.0, 1.0, 8, 8)
    h = 1 / 8
    velocity(s, t) = s^7 - 2s^3 + t
    boundary = PartiallyOpenBoundaryData(
        left_opening=BoundaryInlet((0.25, 0.5); velocity=velocity, acceleration=(s, t) -> 1.0),
        right_opening=BoundaryInlet((0.5, 0.75); velocity=[0.3, -0.2]),
        bottom_opening=BoundaryInlet((0.0, 0.25); velocity=0.4),
        top_opening=BoundaryOpening((0.25, 0.75)),
    )
    context = _po_context(cavity, _po_models(h), boundary)
    ops = context.scheme_operators
    t = 0.7
    b = _ICH._pc_inlet_velocity(boundary, context, t)
    bdot = _ICH._pc_inlet_acceleration(boundary, context, t)
    U, V = classified_velocity_arrays!(zeros(9, 8), zeros(8, 9), ops, zeros(ops.nfree), b)
    mean(a, c) = ((c^8 - a^8) / 8 - (c^4 - a^4) / 2) / (c - a) + t
    @test U[1, 3] ≈ mean(0.25, 0.375) rtol=1e-14
    @test U[1, 4] ≈ mean(0.375, 0.5) rtol=1e-14
    @test U[9, 5:6] == [-0.3, 0.2]
    @test V[1:2, 1] == [0.4, 0.4]
    @test iszero(U[1, [1, 2, 5, 6, 7, 8]]) && iszero(U[9, [1, 2, 3, 4, 7, 8]]) && iszero(V[3:8, 1])
    @test iszero(V[:, 9])
    @test all(x -> isapprox(x, 1.0; rtol=1e-15), bdot[_ich_inlet_indices(ops, :left)])
    @test iszero(bdot[_ich_inlet_indices(ops, :right)]) && iszero(bdot[_ich_inlet_indices(ops, :bottom)])
    @test count(!iszero, b) == 6 && count(!iszero, bdot) == 2
    # Without inlets there is no prescribed vector, and the scheme is the
    # one of the pressure-driven configurations.
    plain = _po_context(cavity, _po_models(h), PartiallyOpenBoundaryData(top_opening=BoundaryOpening((0.25, 0.75))))
    @test _ICH._pc_inlet_velocity(plain.numerics.scheme.boundary, plain, t) === nothing
end

# ------------------------------------------------------------------------------
# Exact algebra
# ------------------------------------------------------------------------------

@testset "Velocity inlets: exact solvability, divergence theorem and the discrete Poiseuille flow" begin
    # With at least one opening, D is onto: D u = G - D_P b is solvable for
    # every G and every inlet vector b, and the realized divergence satisfies
    # the divergence theorem with the inlet faces counted.
    _, channel = _po_metrics(2.0, 1.0, 6, 3)
    _, cavity = _po_metrics(1.0, 1.0, 4, 4)
    cases = (
        (channel, 1 // 3, _ich_channel()),
        (cavity, 1 // 4, PartiallyOpenBoundaryData(left_opening=BoundaryInlet((0.25, 0.75); velocity=1.0),
                                                   bottom_opening=BoundaryOpening((0.5, 1.0)))),
        # An inlet and an opening meeting at the corner (0, 0), and an inlet
        # reaching the corner (1, 1).
        (cavity, 1 // 4, PartiallyOpenBoundaryData(bottom_opening=BoundaryInlet((0.0, 0.5); velocity=1.0),
                                                   left_opening=BoundaryOpening((0.0, 0.25)),
                                                   top_opening=BoundaryInlet((0.75, 1.0); velocity=1.0))),
    )
    for (metrics, h, boundary) in cases
        ops = _po_exact_operators(boundary, metrics, h)
        Nx, Ny = metrics.Nx, metrics.Ny
        nc = Nx * Ny
        D, H, DP = Matrix(ops.D), Matrix(ops.H), Matrix(ops.D_prescribed)
        M, W = Diagonal(ops.velocity_mass), Diagonal(ops.cell_volume)
        @test M * H == -transpose(D) * W
        @test _po_rank(D) == nc
        nu = [1 + _ICHQ(mod(2i + 5j, 7), 6) for i in 1:Nx, j in 1:Ny]
        L = Matrix(build_classified_viscous_operator(ops, nu))
        b = zeros(_ICHQ, ops.nprescribed)
        inlets = vcat([_ich_inlet_indices(ops, s) for s in (:left, :right, :bottom, :top)]...)
        @test !isempty(inlets)
        b[inlets] .= [_ICHQ(mod(3k, 7) - 2, 5) for k in eachindex(inlets)]
        G = [_ICHQ(mod(3i + j, 5) - 1, 7) for i in 1:Nx, j in 1:Ny]
        r = [_ICHQ(mod(5k, 9) - 4, 3) for k in 1:ops.nfree]
        dt = _ICHQ(1, 10)
        K = [I - dt * L dt * H; D zeros(_ICHQ, nc, nc)]
        @test _po_rank(K) == ops.nfree + nc
        u = (K \ vcat(r, vec(G) .- DP * b))[1:ops.nfree]
        @test D * u .+ DP * b == vec(G)
        U, V = zeros(_ICHQ, Nx + 1, Ny), zeros(_ICHQ, Nx, Ny + 1)
        classified_velocity_arrays!(U, V, ops, u, b)
        @test classified_prescribed_velocity(ops, U, V) == b
        @test classified_boundary_velocity_flux(ops, U, V).total == sum(ops.cell_volume .* vec(G))
    end

    # The discrete Poiseuille flow through a channel [0, 2] x [0, 1] on 8 x 4
    # cells with the inlet velocity U_j = A (y_j (1 - y_j) + h^2/4) prescribed
    # at x = 0 and the pressure datum 0 at x = 2: U = U_j on every x-face,
    # V = 0 and p_K = 2 nu A (Lx - x_K) solve D u + D_P b = 0 and
    # L u + l(b) + E_Gamma = H p exactly. Next to the inlet the shear rate of
    # a vertex of the side x = 0 is (b_j - b_{j-1})/h, the same as at the
    # vertex x = h, so the rows of the first column of V-faces vanish, and the
    # rows of the first interior x-faces are those of the interior.
    _, metrics = _po_metrics(2.0, 1.0, 8, 4)
    h = _ICHQ(1, 4)
    nu, A, Lx = _ICHQ(1, 20), _ICHQ(6), _ICHQ(2)
    ops = _po_exact_operators(_ich_channel(), metrics, 1 // 4)
    y = [(j - _ICHQ(1, 2)) * h for j in 1:4]
    x = [(i - _ICHQ(1, 2)) * h for i in 1:8]
    U = [A * (y[j] * (1 - y[j]) + h^2 / 4) for i in 1:9, j in 1:4]
    V = zeros(_ICHQ, 8, 5)
    u = classified_velocity_vector(ops, U, V)
    b = classified_prescribed_velocity(ops, U, V)
    @test b[_ich_inlet_indices(ops, :left)] == U[1, :]
    @test iszero(ops.D * u .+ ops.D_prescribed * b)
    nus = fill(nu, 8, 4)
    L = build_classified_viscous_operator(ops, nus)
    load = classified_viscous_affine_load(ops, nus, b, zeros(_ICHQ, size(ops.S_tangential, 2)))
    @test !iszero(load)
    E = zeros(_ICHQ, ops.nfree)
    E[ops.pressure_faces] .= classified_traction_load(ops, nus, zeros(_ICHQ, 8, 4), zeros(_ICHQ, 4))
    p = [2nu * A * (Lx - x[i]) for i in 1:8, j in 1:4]
    @test L * u .+ load .+ E == ops.H * vec(p)
    @test all(iszero((L * u .+ load)[ops.yfree[1, j]]) for j in 2:4)
end

# ------------------------------------------------------------------------------
# Rows next to an inlet, sampling and the Poiseuille control
# ------------------------------------------------------------------------------

@testset "Velocity inlets: the viscous rows next to an inlet and the samples of the data" begin
    # Constant viscosity: the viscous acceleration of the free faces next to
    # the inlet, L u + l(b, tau), against the literal stencils of
    # div(2 nu eps(u)) with the inlet velocity b and the tangential velocity
    # tau of the side x = 0 (here nonzero on the inlet):
    #   x-face (2, j): 2 nu (U_3 - 2U_2 + U_1)/h^2 + nu (s(2, j+1) - s(2, j))/h,
    #   V-face (1, j): 2 nu (V_{j+1} - 2V_j + V_{j-1})/h^2 + nu (s_h - s_0)/h,
    # with the shear rates s = du/dy + dv/dx of the vertices, at x = 0
    # s_0 = (b_j - b_{j-1})/h + (V_j - tau_j)/(h/2) (vertex weight h^2/2).
    N = 8
    h = 1 / N
    nu = 0.05
    grid, metrics = _po_metrics(1.0, 1.0, N, N)
    tau(y, t) = 0.2 * y * (1 - y) + t
    inflow(y, t) = 1 + 0.5 * y^2 + t
    calls = Dict(name => Float64[] for name in (:velocity, :acceleration, :phi))
    record(name, f) = (s, t) -> (push!(calls[name], t); f(s, t))
    boundary = PartiallyOpenBoundaryData(
        left_opening=BoundaryInlet((0.0, 1.0); velocity=record(:velocity, inflow),
                                   acceleration=record(:acceleration, (y, t) -> 1.0),
                                   phi_inflow=record(:phi, (y, t) -> 0.0)),
        right_opening=BoundaryOpening((0.0, 1.0)), left_velocity=tau,
    )
    models = _po_models(h; viscosity=ConstantViscosity(nu))
    context = _po_context(metrics, models, boundary)
    ops = context.scheme_operators
    state = _po_disk_state(grid)
    work = allocate_imex_workspace(metrics)
    t = 0.3
    make_velocity_compatible!(state, context, work; t=t)
    b = state.U[1, :]
    @test b == _ICH._pc_inlet_velocity(boundary, context, t)[_ich_inlet_indices(ops, :left)]
    Z = zeros(N, N)
    F = _ICH._pc_freeze(state.phi, Z, Z, state.resource, state.U, state.V, t, context)
    viscous = F.Lu .+ F.viscous_load
    U, V = state.U, state.V
    shear(i, j) = (U[i, j] - U[i, j - 1]) / h + (V[i, j] - V[i - 1, j]) / h      # interior vertex (i, j)
    for j in 2:N - 1
        row = ops.xfree[2, j]
        literal = 2nu * (U[3, j] - 2U[2, j] + U[1, j]) / h^2 + nu * (shear(2, j + 1) - shear(2, j)) / h
        @test viscous[row] ≈ literal rtol=1e-12
        s0 = (U[1, j] - U[1, j - 1]) / h + (V[1, j] - tau((j - 1) * h, t)) / (h / 2)
        sh = shear(2, j)
        literal = 2nu * (V[1, j + 1] - 2V[1, j] + V[1, j - 1]) / h^2 + nu * (sh - s0) / h
        @test viscous[ops.yfree[1, j]] ≈ literal rtol=1e-12
    end

    # Samples of one step: the inlet velocity at t^n (check of the incoming
    # state) and at t^{n+1} (constraint of both stages), four nodes per face;
    # its time derivative at t^n only; the inflow indicator once per face at
    # each evaluation, as the data of an opening.
    foreach(empty!, values(calls))
    dt = 0.01
    report = integrate_step!(state, t, dt, context, work)
    @test calls[:velocity] == vcat(fill(t, 4N), fill(t + dt, 4N))
    @test calls[:acceleration] == fill(t, 4N)
    @test calls[:phi] == vcat(fill(t, N), fill(t + dt, N))
    # The new velocity carries b(t^{n+1}) on the inlet faces, and its realized
    # divergence D u + D_P b equals G.
    @test state.U[1, :] == _ICH._pc_inlet_velocity(boundary, context, t + dt)[_ich_inlet_indices(ops, :left)]
    @test report.constraint_linf <= 1e-12
    # The time level may differ by rounding from the time of the stage that
    # wrote the inlet values (here by one ulp); a larger difference is refused.
    @test diagnostic_pressure(state, prevfloat(t + dt), context, work) isa Matrix{Float64}
    @test occursin("does not carry the inlet data", _po_message(
        () -> diagnostic_pressure(state, t + dt + 1e-9, context, work)))

    # Donors of the inlet: with b > 0 every inlet face has inflow, and its
    # inflow data enter exactly the cells of the first column, through
    # u_f b_in: the indicator rate changes by b_j h/W (data 0 and 1), the
    # resource load by h b_j delta c_in.
    function freeze(phi_in, c_in)
        inlet = PartiallyOpenBoundaryData(left_opening=BoundaryInlet((0.0, 1.0); velocity=inflow, acceleration=1.0,
                                                                     phi_inflow=phi_in, resource_inflow=c_in),
                                          right_opening=BoundaryOpening((0.0, 1.0)))
        c = _po_context(metrics, models, inlet)
        return _ICH._pc_freeze(state.phi, Z, Z, state.resource, state.U, state.V, t + dt, c)
    end
    a, z = freeze(0.0, 0.2), freeze(1.0, 0.7)
    face_inflow = state.U[1, :]
    @test all(>(0), face_inflow)
    expected_R, expected_s = zeros(N, N), zeros(N, N)
    expected_R[1, :] .= face_inflow .* h ./ h^2
    expected_s[1, :] .= h .* face_inflow .* 0.5
    @test maximum(abs, (z.R .- a.R) .- expected_R) <= 1e-12
    @test maximum(abs, (z.s .- a.s) .- vec(expected_s)) <= 1e-14
    @test z.A == a.A
end

@testset "Velocity inlets: the Poiseuille control" begin
    # Channel [0, 4] x [0, 1], Nx = 4 Ny, viscosity 0.05, the discrete
    # Poiseuille profile U_j = 6 (y_j (1 - y_j) + h^2/4) prescribed at the
    # inlet and the pressure datum 0 at the outlet: the flow stays steady, and
    # the diagnostic pressure is p = 2 nu A (Lx - x) = 0.6 (4 - x), the drop
    # 2.4 of the pressure-driven channel. The face means of the continuous
    # profile 6 y (1 - y) carry exactly the flux 1.
    nu, Lx, A = 0.05, 4.0, 6.0
    for Ny in (8, 16, 32)
        Nx = 4Ny
        h = 1 / Ny
        grid, metrics = _po_metrics(Lx, 1.0, Nx, Ny)
        models = _po_models(h; growth=NoGrowth(), viscosity=ConstantViscosity(nu))
        profile = [A * (y * (1 - y) + h^2 / 4) for y in grid.y_p]
        context = _po_context(metrics, models, _ich_channel(velocity=profile))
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
        @test maximum(abs, pressure .- [2nu * A * (Lx - x) for x in grid.x_p, y in grid.y_p]) <= 1e-10

        parabola = _po_context(metrics, models, _ich_channel(velocity=(y, t) -> 6y * (1 - y), acceleration=0.0))
        state = FSIState(zeros(Nx + 1, Ny), zeros(Nx, Ny + 1), zeros(Nx, Ny), ones(Nx, Ny), ones(Nx, Ny),
                         ones(Nx, Ny), zeros(Nx, Ny))
        make_velocity_compatible!(state, parabola, work)
        flux = classified_boundary_velocity_flux(parabola.scheme_operators, state.U, state.V)
        @test -flux.left ≈ 1 rtol=1e-14
        @test flux.right ≈ 1 rtol=1e-12
    end
end

# ------------------------------------------------------------------------------
# The diagnostic pressure against the differentiated constraint
# ------------------------------------------------------------------------------

@testset "Velocity inlets: the diagnostic pressure satisfies the differentiated constraint" begin
    # Along the semi-discrete solution, D u + D_P b(t) = G(phi, c), and the
    # momentum equation u' = E + L u - H p. The diagnostic pressure is the one
    # for which D u' + D_P db/dt = dG/dt. Checked independently of its
    # formula: dG/dt by central differences of G along the material
    # tendencies (R, c'), db/dt by central differences of the inlet velocity
    # data (not the acceleration datum), at a state with growth, colonies and
    # a time-dependent inlet.
    Ny = 8
    Nx = 2Ny
    grid, metrics = _po_metrics(2.0, 1.0, Nx, Ny)
    models = _po_models(1 / Ny; growth=SaturatingResourceGrowth(0.5, 1.0))
    boundary = _ich_channel(velocity=_ich_inflow(0.5), acceleration=_ich_inflow_rate(0.5),
                            outlet=(y, t) -> 0.1 * cos(pi * y) * t, resource_left=Dirichlet(1.0))
    context = _po_context(metrics, models, boundary)
    ops = context.scheme_operators
    work = allocate_imex_workspace(metrics)
    t = 0.1
    state = _pch_colony_state(grid; speed=0.2)
    make_velocity_compatible!(state, context, work; t=t)
    p = [0.1 * sin(pi * x / 2) * y for x in grid.x_p, y in grid.y_p]
    q = [0.05 * cos(pi * y) * x / 2 for x in grid.x_p, y in grid.y_p]
    F = _ICH._pc_freeze(state.phi, p, q, state.resource, state.U, state.V, t, context)
    pressure = _ICH._pc_diagnostic_pressure(state.phi, p, q, state.resource, state.U, state.V, t, context)
    acceleration = F.E .+ F.Lu .- ops.H * vec(pressure)
    W = ops.cell_volume
    rate = reshape((F.A * (W .* vec(state.resource)) .+ F.s) ./ W, Nx, Ny)
    growth(phi, c) = _ICH._pc_growth(phi, c, context)
    delta = 1e-4
    Gdot = (growth(state.phi .+ delta .* F.R, state.resource .+ delta .* rate) .-
            growth(state.phi .- delta .* F.R, state.resource .- delta .* rate)) ./ (2delta)
    bdot = (_ICH._pc_inlet_velocity(boundary, context, t + delta) .-
            _ICH._pc_inlet_velocity(boundary, context, t - delta)) ./ (2delta)
    inlet_term = ops.D_prescribed * bdot
    residual = ops.D * acceleration .+ inlet_term .- vec(Gdot)
    @test maximum(abs, inlet_term) > 1
    @test maximum(abs, residual) <= 1e-6 * maximum(abs, inlet_term)
    # The acceleration datum is the derivative of the velocity data.
    @test maximum(abs, _ICH._pc_inlet_acceleration(boundary, context, t) .- bdot) <= 1e-7 * maximum(abs, bdot)
    # The public diagnostic pressure of the state is the same pressure (the
    # log tensor reconstructed from the state).
    sxx, syy, sxy = similar(p), similar(p), similar(p)
    sigma_from_psi!(sxx, syy, sxy, p, q)
    copyto!(state.sigma_xx, sxx); copyto!(state.sigma_yy, syy); copyto!(state.sigma_xy, sxy)
    @test maximum(abs, diagnostic_pressure(state, t, context, work) .- pressure) <= 1e-10
end

# ------------------------------------------------------------------------------
# A growing channel with a time-dependent inlet
# ------------------------------------------------------------------------------

@testset "Velocity inlets: balances and bounds with a time-dependent inlet and backflow" begin
    # Two colonies grow in a channel [0, 4] x [0, 1] fed by a time-dependent
    # inlet; the resource enters through the inlet by advection (c_in = 1)
    # and diffusion (Dirichlet c_D = 1), and the outlet pressure varies along
    # the outlet so that part of it has backflow (with the slope 0.6 of the
    # pressure-driven test there is none here: the inlet fixes the flux).
    # Then an x-periodic channel
    # with an inlet in part of its bottom side and its top side open.
    Ny = 8
    Nx = 4Ny
    h = 1 / Ny
    grid, metrics = _po_metrics(4.0, 1.0, Nx, Ny)
    models = _po_models(h; growth=SaturatingResourceGrowth(0.5, 1.0))
    boundary = _ich_channel(velocity=_ich_inflow(0.3), acceleration=_ich_inflow_rate(0.3),
                            outlet=(y, t) -> 1.2 * (y - 0.5), resource_left=Dirichlet(1.0))
    context = _po_context(metrics, models, boundary)
    ops = context.scheme_operators
    work = allocate_imex_workspace(metrics)
    state = _pch_colony_state(grid; speed=0.2)
    make_velocity_compatible!(state, context, work)
    left = _ich_inlet_indices(ops, :left)
    t = 0.0
    outflow, backflow, steps = 0, 0, 0
    while t < 0.4 - 1e-12
        report, dt, _ = integrate_step_admissible!(state, t, min(0.05, 0.4 - t), context, work)
        t += dt
        steps += 1
        outflow += count(>(0), state.U[Nx + 1, :])
        backflow += count(<(0), state.U[Nx + 1, :])
        @test state.U[1, :] == _ICH._pc_inlet_velocity(boundary, context, t)[left]
        ledger = report.ledger
        for j in 1:3
            @test abs(ledger.mixture_outflow[j] - ledger.growth_production[j]) <=
                  1e-13 * max(1, abs(ledger.growth_production[j]))
        end
        @test report.constraint_linf <= 1e-12 && report.provisional_constraint_linf <= 1e-12
        @test abs(report.phase_balance_defect) <= 1e-14
        @test abs(report.complement_balance_defect) <= 1e-14
        @test abs(report.resource_balance_defect) <= 1e-14
        w = ledger.weights
        recomposed = ledger.resource_integral[2] - ledger.resource_integral[1] - dt * sum(
            w[j] * (ledger.resource_source[j] - ledger.consumption[j] - ledger.resource_advective_outflow[j] -
                    ledger.resource_diffusive_wall[j] - ledger.resource_diffusive_outlet[j]) for j in 1:2)
        @test abs(recomposed) <= 1e-14
        @test 0 <= report.minimum_phi && report.maximum_phi <= 1
        @test report.minimum_resource >= 0 && report.non_spd_cells == 0
    end
    @test outflow > 0 && backflow > 0 && steps >= 8
    flux = classified_boundary_velocity_flux(ops, state.U, state.V)
    # The face means of 1.2 y (1 - y) f(t) carry the flux 1.2 f(t)/6.
    @test -flux.left ≈ 0.2 * (1 + 0.5 * sin(5t)) rtol=1e-13

    # A channel periodic in x with an inlet in part of its bottom side.
    grid, metrics = _po_metrics(1.0, 1.0, 8, 8; periodic_x=true)
    boundary = PartiallyOpenBoundaryData(
        bottom_opening=BoundaryInlet((0.25, 0.75); velocity=(x, t) -> 0.3 * (1 + t), acceleration=0.3,
                                     phi_inflow=1.0, resource_inflow=0.5),
        top_opening=BoundaryOpening((0.0, 1.0); resource_inflow=0.2),
    )
    context = _po_context(metrics, _po_models(1 / 8), boundary)
    work = allocate_imex_workspace(metrics)
    state = _po_disk_state(grid; swirl=0.0)
    make_velocity_compatible!(state, context, work)
    t = 0.0
    for n in 1:6
        report = integrate_step!(state, t, 0.02, context, work)
        t += 0.02
        @test all(j -> abs(report.ledger.mixture_outflow[j] - report.ledger.growth_production[j]) <= 1e-13, 1:3)
        @test abs(report.phase_balance_defect) <= 1e-14 && abs(report.resource_balance_defect) <= 1e-14
        @test 0 <= report.minimum_phi && report.maximum_phi <= 1 && report.minimum_resource >= 0
        @test state.V[3:6, 1] == _ICH._pc_inlet_velocity(boundary, context, t)[_ich_inlet_indices(
            context.scheme_operators, :bottom)]
        @test all(v -> isapprox(v, 0.3 * (1 + t); rtol=1e-15), state.V[3:6, 1])
    end
end

@testset "Velocity inlets: flow reversal through an inlet" begin
    # A channel [0, 4] x [0, 1] on 16 x 4 cells whose inlet velocity
    # v_in(y, t) = 4 y (1 - y) (1 - t/0.045) reverses at t = 0.045. Before,
    # the inlet faces carry inflow with the inflow data (phi_in = 0.9,
    # c_in = 2, a sheared tensor); after, outflow with interior donors, while
    # the outlet x = 4 takes backflow with its own data (phi_in = 0,
    # c_in = 0.5). In the step (0.04, 0.05) the predictor evaluation sees
    # inflow and the provisional evaluation outflow on every inlet face. The
    # provisional state of every step is rebuilt from the public tendencies
    # (the predictor of the scheme: Euler for phi and Psi, backward Euler for
    # m = W c, the saddle system with D u = G - D_P b(t^{n+1})), and each
    # stage of the ledger is recomputed face by face with the donors of the
    # velocity of that stage: the UWCDI phase fluxes, the advective resource
    # transfers, the diffusive transfers of the Dirichlet data on the inlet
    # side and on the bottom wall, and the mixture outflow. The complete
    # Courant numbers of u^n and u~ include the inlet and outlet faces.
    Nx, Ny = 16, 4
    h = 1 / Ny
    grid, metrics = _po_metrics(4.0, 1.0, Nx, Ny)
    tau = 0.045
    phi_in, c_in, c_out, c_left, c_bottom = 0.9, 2.0, 0.5, 1.5, 0.8
    boundary = _ich_channel(velocity=(y, t) -> 4 * y * (1 - y) * (1 - t / tau),
                            acceleration=(y, t) -> -4 * y * (1 - y) / tau, phi_inflow=phi_in,
                            sigma_inflow=_po_sigma(0.05, 0.03), resource_inflow=c_in, outlet_resource=c_out,
                            resource_left=Dirichlet(c_left), resource_bottom=Dirichlet(c_bottom))
    models = _po_models(h; growth=SaturatingResourceGrowth(0.5, 1.0))
    context = _po_context(metrics, models, boundary)
    ops = context.scheme_operators
    work = allocate_imex_workspace(metrics)
    phi0 = [x < 1.0 ? 0.3 : x < 1.5 ? 0.6 * (1.5 - x) : 0.0 for x in grid.x_p, y in grid.y_p]
    c0 = [1.0 + 0.1 * y for x in grid.x_p, y in grid.y_p]
    p0 = [0.05 * y for x in grid.x_p, y in grid.y_p]
    q0 = fill(-0.02, Nx, Ny)
    sxx, syy, sxy = similar(p0), similar(p0), similar(p0)
    sigma_from_psi!(sxx, syy, sxy, p0, q0)
    state = FSIState([4 * y * (1 - y) for x in grid.x_u, y in grid.y_p], zeros(Nx, Ny + 1), phi0, c0, sxx, syy, sxy)
    make_velocity_compatible!(state, context, work; t=0.0)

    alpha = 1 / h
    diffusivity(phi) = 1 ./ ((1 .- phi) ./ 0.05 .+ phi ./ 0.025)
    phase_bc = BoundaryConditionSetup(AdvectiveOutflow(fill(phi_in, Ny)), AdvectiveOutflow(zeros(Ny)),
                                      Neumann(0.0), Neumann(0.0))
    courant(U, V, dt) = dt * maximum((abs(U[i, j]) + abs(U[i + 1, j])) / h + (abs(V[i, j]) + abs(V[i, j + 1])) / h
                                     for i in 1:Nx, j in 1:Ny)
    # Outward boundary fluxes with the donors of the velocity (U, V) itself.
    # With `inflow_donors`, the inlet faces take the inflow data whatever
    # the sign of their velocity (the donors of the other stage at the
    # reversal), to show that the comparison distinguishes the donors.
    function phase_outflow(U, phi; inflow_donors=false)
        nx, _ = EulerianFSI.PhaseFieldMethods._normal_components_on_faces(phi, metrics, phase_bc, 0.01)
        flux(u, donor, n) = donor * (u + abs(u) / alpha * n * (1 - donor))
        total = 0.0
        for j in 1:Ny
            total -= h * flux(U[1, j], (inflow_donors || U[1, j] >= 0) ? phi_in : phi[1, j], nx[1, j])
            total += h * flux(U[Nx + 1, j], U[Nx + 1, j] >= 0 ? phi[Nx, j] : 0.0, nx[Nx + 1, j])
        end
        return total
    end
    function advective_transfer(U, y; inflow_donors=false)
        total = 0.0
        for j in 1:Ny
            Q = -h * U[1, j]
            total += inflow_donors ? Q * c_in : max(Q, 0.0) * y[1, j] + min(Q, 0.0) * c_in
            Q = h * U[Nx + 1, j]
            total += max(Q, 0.0) * y[Nx, j] + min(Q, 0.0) * c_out
        end
        return total
    end
    inlet_transfer(phi, y) = sum(h * diffusivity(phi)[1, j] / (h / 2) * (y[1, j] - c_left) for j in 1:Ny)
    wall_transfer(phi, y) = sum(h * diffusivity(phi)[i, 1] / (h / 2) * (y[i, 1] - c_bottom) for i in 1:Nx)
    mixture_outflow(U) = sum(h * (U[Nx + 1, j] - U[1, j]) for j in 1:Ny)
    close(a, b) = abs(a - b) <= 1e-14 * max(1.0, abs(b))

    t, dt = 0.0, 0.01
    reversal_seen, inlet_outflow, outlet_backflow = false, 0, 0
    max_defect = 0.0
    for n in 1:10
        U_n, V_n, phi_n, c_n = copy(state.U), copy(state.V), copy(state.phi), copy(state.resource)
        # The logarithm of the step: the cache of the workspace, or, before
        # the first step, the logarithm reconstructed from the stored tensor.
        psi_p, psi_q, reconstructed = _ICH._pc_current_psi(work.predictor_corrector, state)
        psi_p, psi_q = copy(psi_p), copy(psi_q)
        report = integrate_step!(state, t, dt, context, work)
        @test report.psi_reconstructed == reconstructed == (n == 1)
        ledger = report.ledger
        # Rebuild the provisional state.
        F0 = predictor_corrector_tendencies(phi_n, psi_p, psi_q, c_n, U_n, V_n, t, context)
        phi_t = phi_n .+ dt .* F0.R
        psi_p_t, psi_q_t = psi_p .+ dt .* F0.Jp, psi_q .+ dt .* F0.Jq
        W = ops.cell_volume
        c_t = reshape(((sparse(1.0I, Nx * Ny, Nx * Ny) - dt * F0.A) \ (W .* vec(c_n) .+ dt .* F0.s)) ./ W, Nx, Ny)
        G_t = zeros(Nx, Ny)
        EulerianFSI.GrowthModels.growth_source!(G_t, models.growth_source, phi_t, c_t)
        L_t = predictor_corrector_tendencies(phi_t, psi_p_t, psi_q_t, c_t, U_n, V_n, t + dt, context).L
        b_1 = classified_prescribed_velocity(ops, state.U, state.V)        # walls 0, inlet b(t^{n+1})
        u_t = solve_classified_saddle(ops, L_t, dt, dt, F0.u .+ dt .* F0.E, vec(G_t) .- ops.D_prescribed * b_1).u
        U_t, V_t = zeros(Nx + 1, Ny), zeros(Nx, Ny + 1)
        classified_velocity_arrays!(U_t, V_t, ops, u_t, b_1)
        @test report.minimum_provisional_phi == minimum(phi_t) && report.maximum_provisional_phi == maximum(phi_t)
        @test isapprox(report.minimum_provisional_resource, minimum(c_t); rtol=1e-12)

        # Complete Courant numbers, bounds and positivity at both stages.
        @test report.transport_cfl == courant(U_n, V_n, dt)
        @test isapprox(report.provisional_transport_cfl, courant(U_t, V_t, dt); rtol=1e-12)
        @test report.provisional_transport_cfl <= 1
        @test all(0 .<= phi_t .<= 1) && all(0 .<= state.phi .<= 1)
        @test all(c_t .>= 0) && all(state.resource .>= 0)

        # The stage-local ledger, face by face.
        @test close(ledger.phase_outflow[1], phase_outflow(U_n, phi_n))
        @test close(ledger.phase_outflow[2], phase_outflow(U_t, phi_t))
        @test close(ledger.resource_advective_outflow[1], advective_transfer(U_n, c_n))
        @test close(ledger.resource_advective_outflow[2], advective_transfer(U_t, state.resource))
        @test close(ledger.resource_diffusive_outlet[1], inlet_transfer(phi_n, c_n))
        @test close(ledger.resource_diffusive_outlet[2], inlet_transfer(phi_t, state.resource))
        @test close(ledger.resource_diffusive_wall[1], wall_transfer(phi_n, c_n))
        @test close(ledger.resource_diffusive_wall[2], wall_transfer(phi_t, state.resource))
        for (j, U) in enumerate((U_n, U_t, state.U))
            @test close(ledger.mixture_outflow[j], mixture_outflow(U))
            @test abs(ledger.mixture_outflow[j] - ledger.growth_production[j]) <= 1e-13
        end
        # The balances.
        for defect in (report.phase_balance_defect, report.complement_balance_defect, report.resource_balance_defect)
            @test abs(defect) <= 1e-14
            max_defect = max(max_defect, abs(defect))
        end
        @test report.theta == 0.5 && report.non_spd_cells == 0

        if all(>(0), U_n[1, :]) && all(<(0), U_t[1, :])
            # The reversal step: inflow donors at the predictor evaluation,
            # interior donors at the provisional one.
            reversal_seen = true
            @test t == 0.04
            @test abs(ledger.phase_outflow[2] - phase_outflow(U_t, phi_t; inflow_donors=true)) > 1e-4
            @test abs(ledger.resource_advective_outflow[2] -
                      advective_transfer(U_t, state.resource; inflow_donors=true)) > 1e-4
        end
        inlet_outflow += count(<(0), state.U[1, :])
        outlet_backflow += count(<(0), state.U[Nx + 1, :])
        t += dt
    end
    @test reversal_seen && inlet_outflow >= 4Ny && outlet_backflow > 0
    @info "Flow reversal through an inlet: largest balance defect $max_defect"
end

@testset "Velocity inlets: the pressure is unique and follows the datum of the outlet" begin
    Ny = 8
    Nx = 4Ny
    grid, metrics = _po_metrics(4.0, 1.0, Nx, Ny)
    models = _po_models(1 / Ny)
    runs = map((0.0, 2.5)) do shift
        boundary = _ich_channel(velocity=_ich_inflow(0.3), acceleration=_ich_inflow_rate(0.3),
                                outlet=(y, t) -> 0.1 * sin(pi * y) + shift)
        context = _po_context(metrics, models, boundary)
        work = allocate_imex_workspace(metrics)
        state = _pch_colony_state(grid; speed=0.2)
        make_velocity_compatible!(state, context, work)
        for n in 1:8
            integrate_step!(state, 0.02(n - 1), 0.02, context, work)
        end
        (state=state, pressure=diagnostic_pressure(state, 0.16, context, work))
    end
    a, b = runs
    @test maximum(abs, b.pressure .- a.pressure .- 2.5) <= 1e-12
    @test maximum(abs, a.state.U .- b.state.U) <= 1e-12 && maximum(abs, a.state.V .- b.state.V) <= 1e-12
    @test maximum(abs, a.state.phi .- b.state.phi) <= 1e-12
end

@testset "Velocity inlets: initialization, rejection with time-dependent data, retry and atomic commit" begin
    Ny = 8
    Nx = 4Ny
    h = 1 / Ny
    grid, metrics = _po_metrics(4.0, 1.0, Nx, Ny)
    models = _po_models(h; growth=SaturatingResourceGrowth(0.5, 1.0))
    # The inlet speeds up sharply after t = 0.12: a step across it with a
    # Courant-admissible start produces a provisional velocity that is not.
    surge(t) = 0.5 + 1e6 * max(t - 0.12, 0.0)^2
    surge_rate(t) = 2e6 * max(t - 0.12, 0.0)
    boundary = _ich_channel(velocity=(y, t) -> 4y * (1 - y) * surge(t),
                            acceleration=(y, t) -> 4y * (1 - y) * surge_rate(t))
    context = _po_context(metrics, models, boundary)
    ops = context.scheme_operators
    work = allocate_imex_workspace(metrics)
    state = _pch_colony_state(grid; speed=0.0)
    G = _ICH._pc_growth(state.phi, state.resource, context)
    result = make_velocity_compatible!(state, context, work; t=0.1)
    @test result.constraint_linf <= 1e-12
    b = _ICH._pc_inlet_velocity(boundary, context, 0.1)
    @test classified_prescribed_velocity(ops, state.U, state.V) == b
    @test maximum(abs, ops.D * classified_velocity_vector(ops, state.U, state.V) .+ ops.D_prescribed * b .- vec(G)) <= 1e-12
    # A state at another time than its inlet data is refused, unchanged.
    integrate_step!(state, 0.1, 0.01, context, work)
    reference, cache = _po_copy(state), _po_cache(work)
    @test occursin("does not carry the inlet data", _po_message(() -> integrate_step!(state, 0.3, 0.01, context, work)))
    @test occursin("does not carry the inlet data", _po_message(() -> diagnostic_pressure(state, 0.3, context, work)))
    @test _po_same(state, reference) && _po_cache(work) == cache
    t = 0.11
    # Stage 1: beyond the Courant limit at t^n.
    rate = transport_cfl_number(state.U, state.V, 1.0, metrics)
    err = try integrate_step!(state, t, 2 / rate, context, work); nothing catch e; e end
    @test err isa InadmissibleTimeStep && err.stage == 1
    @test _po_same(state, reference) && _po_cache(work) == cache
    # Stage 2: the inlet at t^{n+1} drives the provisional velocity beyond
    # the limit; nothing is written. The admissible retry halves the step,
    # and equals a direct step of the accepted size.
    dt = 0.5 / rate
    @test t + dt > 0.15
    err = try integrate_step!(state, t, dt, context, work); nothing catch e; e end
    @test err isa InadmissibleTimeStep && err.stage == 2 && err.cfl > 1
    @test _po_same(state, reference) && _po_cache(work) == cache
    direct_work = deepcopy(work)
    report, dt_taken, rejections = integrate_step_admissible!(state, t, dt, context, work)
    @test rejections >= 1 && dt_taken < dt && report.provisional_transport_cfl <= 1
    direct = _po_copy(reference)
    direct_report = integrate_step!(direct, t, dt_taken, context, direct_work)
    @test _po_same(direct, state) && isequal(direct_report.ledger, report.ledger)
    @test state.U[1, :] == _ICH._pc_inlet_velocity(boundary, context, t + dt_taken)[_ich_inlet_indices(ops, :left)]
end

# ------------------------------------------------------------------------------
# Transposition: an inlet in the side x = 0 against one in the bottom side
# ------------------------------------------------------------------------------

@testset "Velocity inlets: transposition of a domain with an inlet in its bottom side" begin
    # Domain A: [0, 1.5] x [0, 1] on 12 x 8 cells, a time-dependent inlet in
    # part of the bottom side, an opening in the top side, moving side walls,
    # growth. Domain B: its image under (x, y) -> (y, x), with the inlet in
    # the side x = 0 and the opening in the side x = 1. The trajectory of B is
    # the transposed trajectory of A.
    h = 1 / 8
    inflow(s, t) = 0.4 * sin(2pi * (s - 0.25)) * (1 + t)
    inflow_rate(s, t) = 0.4 * sin(2pi * (s - 0.25))
    first(sigma) = BoundaryInlet((0.25, 0.75); velocity=inflow, acceleration=inflow_rate, phi_inflow=0.0,
                                 sigma_inflow=sigma, resource_inflow=0.7)
    second() = BoundaryOpening((0.0, 1.5); pressure=(s, t) -> 0.1 * s, resource_inflow=0.4)
    sig = _po_sigma(0.05, -0.03)
    sigT = (xx = sig.yy, yy = sig.xx, xy = sig.xy)
    wall(s, t) = 0.3 * s * (1 - s) * (1 + t)
    A = PartiallyOpenBoundaryData(bottom_opening=first(sig), top_opening=second(), left_velocity=wall,
                                  right_velocity=-0.2, bottom_velocity=(s, t) -> 0.1 * s,
                                  resource_bottom=Dirichlet(0.9))
    B = PartiallyOpenBoundaryData(left_opening=first(sigT), right_opening=second(), bottom_velocity=wall,
                                  top_velocity=-0.2, left_velocity=(s, t) -> 0.1 * s, resource_left=Dirichlet(0.9))
    gA, mA = _po_metrics(1.5, 1.0, 12, 8)
    _, mB = _po_metrics(1.0, 1.5, 8, 12)
    cA = _po_context(mA, _po_models(h), A)
    cB = _po_context(mB, _po_models(h), B)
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
    rejected = 0
    for n in 1:10
        dt = n == 4 ? 0.5 : 0.02
        ra, ka, na = integrate_step_admissible!(sa, t, dt, cA, wa)
        rb, kb, nb = integrate_step_admissible!(sb, t, dt, cB, wb)
        @test ka == kb && na == nb
        @test deviation(sa, sb) <= 1e-13
        for name in (:mixture_outflow, :phase_outflow, :resource_advective_outflow, :resource_diffusive_outlet)
            @test all(abs.(getfield(ra.ledger, name) .- getfield(rb.ledger, name)) .<= 1e-13)
        end
        rejected += na
        t += ka
    end
    @test rejected > 0
    @test maximum(abs, permutedims(diagnostic_pressure(sa, t, cA, wa)) .- diagnostic_pressure(sb, t, cB, wb)) <= 1e-12
    fa = classified_boundary_velocity_flux(cA.scheme_operators, sa.U, sa.V)
    fb = classified_boundary_velocity_flux(cB.scheme_operators, sb.U, sb.V)
    @test abs(fa.bottom - fb.left) <= 1e-14 && fa.bottom != 0
end

# ------------------------------------------------------------------------------
# Fixed-grid temporal order
# ------------------------------------------------------------------------------

# Fixed-grid order study of a channel [0, 2] x [0, 1] on 8 x 4 cells with a
# time-dependent inlet over the whole side x = 0, an outlet with
# time-dependent pressure data at x = 2, inflow data, a time-dependent
# Dirichlet resource datum at the inlet, growth and a moving top wall,
# against the RK4 solution of the reduced system with D u = G - D_P b(t).
# `slope` is the vertical slope (times 3/Ny) of the log component q.
function _ich_order_study(; slope)
    Nx, Ny = 8, 4
    h = 1 / Ny
    grid, metrics = _po_metrics(2.0, 1.0, Nx, Ny)
    inflow(y, t) = (2 * y * (1 - y) + 0.1) * (1 + 0.3 * sin(4t))
    inflow_rate(y, t) = (2 * y * (1 - y) + 0.1) * 1.2 * cos(4t)
    boundary = _ich_channel(velocity=inflow, acceleration=inflow_rate, outlet=(y, t) -> 0.02 * cos(pi * y) * (1 + t),
                            phi_inflow=0.25, sigma_inflow=_po_sigma(0.04, -0.03), resource_inflow=0.8,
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
    q0 = [-0.06 + slope * s * (j - 1) + 0.12s * (i - 1) for i in 1:Nx, j in 1:Ny]
    c0 = [0.5 + 0.055s * (i - 1) + 0.045s * (j - 1) for i in 1:Nx, j in 1:Ny]
    Ug = [2 * y * (1 - y) + 0.1 + 0.1 * sin(pi * x / 2) * cos(pi * y) for x in grid.x_u, y in grid.y_p]
    Vg = [-0.1 * cos(pi * x / 2) * sin(pi * y) for x in grid.x_p, y in grid.y_v]
    return _po_order_core((grid=grid, metrics=metrics, boundary=boundary, models=models, phi0=phi0, p0=p0, q0=q0,
                           c0=c0, Ug=Ug, Vg=Vg, nu=0.04); T=0.02, counts=(8, 16, 32), substeps=512)
end

@testset "Velocity inlets: second order in time with a time-dependent inlet and growth" begin
    # The fixture has no join along its trajectories (no face velocity
    # changes sign, no Koren limiter face changes branch); its slope 0.2 of
    # the log component q is steep enough for the kinematic source not to
    # move any face to another limiter branch. The original fixture, with
    # the slope 0.07, is kept below as supplementary evidence.
    r = _ich_order_study(slope=0.2)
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

@testset "Velocity inlets: convergence in time with limiter-branch transitions along the trajectory" begin
    # Supplementary evidence: the original fixture of the inlet order study,
    # with the slope 0.07 of q. The shear of the inflow moves Koren limiter
    # faces of q to the other branch along the trajectories (59 face-steps
    # along the 32-step run). Finitely many such transitions keep second
    # order, but the defect of a step containing one depends on where it
    # falls in the step, so the ratios are not those of a smooth trajectory;
    # the test asserts that transitions occur, that every error component
    # decreases under step halving and that the mean observed order is two.
    # Measured: state ratios 3.993, 3.995; pressure 3.987, 4.072.
    r = _ich_order_study(slope=0.07)
    @test !r.smooth && r.transitions.branches > 0
    @test all(==(0.5), r.thetas)
    @test maximum(r.constraints) <= 1e-13
    for k in 1:9
        e = [c[k] for c in r.components]
        @test all(e[1:end-1] .> e[2:end])
    end
    mean_order(e) = log2(e[1] / e[end]) / (length(e) - 1)
    @test 1.9 <= mean_order(r.state) <= 2.1
    @test 1.9 <= mean_order(r.pressure) <= 2.1
    @test 0 < r.reference_change <= 1e-3 * r.state[end]
end

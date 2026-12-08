using Test
using LinearAlgebra
using SparseArrays
using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.LogStructureTensor
using EulerianFSI.Operators: velocity_gradient
using EulerianFSI.MomentumTransport: conservative_convection

# The predictor-corrector on closed domains: cavities bounded by walls and
# channels periodic in x between walls, with prescribed tangential wall
# velocities, no growth and the mean-zero pressure gauge. The checks cover the
# configuration gate, the gauge, the path of the wall data into the operators,
# the corner convention of a lid, exact Couette controls, a time-dependent
# moving-wall problem, atomic rejection, and the balances of an elastic disk in
# a lid-driven cavity.

const _CD = EulerianFSI.TimeIntegrationIMEX

function _cd_metrics(Lx, Ly, Nx, Ny; periodic_x=false, periodic_y=false, stretch_y=:uniform)
    grid = generate_grid(Lx, Ly, Nx, Ny; stretch_x=:uniform, stretch_y=stretch_y)
    return grid, build_mesh_metrics(grid; periodic_x=periodic_x, periodic_y=periodic_y)
end

_cd_numerics(boundary; cfl_max=1.0) =
    IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary, cfl_max=cfl_max))
_cd_context(metrics, models, boundary; cfl_max=1.0) =
    build_imex_context(metrics, models; numerics=_cd_numerics(boundary; cfl_max=cfl_max))

function _cd_models(h; viscosity=HarmonicPhaseViscosity(0.05, 0.2), elastic=LinearInternalTensorStress(0.5),
                    consumption=SaturatingResourceConsumption(0.3, 1.0), body_force=NoBodyForce())
    return FSIModels(viscosity=viscosity, diffusivity=HarmonicPhaseDiffusivity(0.05, 0.025),
                     resource_consumption=consumption, elastic_stress=elastic,
                     phase_field_method=PirozzoliUWCDIPhaseField(1 / h; delta_normal=0.01),
                     body_force=body_force)
end

# A lid of unit peak speed that vanishes at the corners, set into motion with
# R(t) = 1 - exp(-(t/tau)^2), which is infinitely differentiable.
_cd_smooth_lid(Lx; tau=0.25) = (x, t) -> 16 * (x / Lx)^2 * (1 - x / Lx)^2 * (1 - exp(-(t / tau)^2))

# An elastic disk with a pre-strained log tensor and a resource, in a swirl
# whose normal velocities vanish on the walls of the unit cavity.
function _cd_disk_state(grid; swirl=0.3)
    Nx, Ny = length(grid.x_p), length(grid.y_p)
    phi = [0.5 + 0.45 * tanh((0.2 - hypot(x - 0.6, y - 0.5)) / 0.06) for x in grid.x_p, y in grid.y_p]
    c = [1.0 + 0.3 * cos(pi * x) * y for x in grid.x_p, y in grid.y_p]
    p = [0.2 * sin(pi * x) * y for x in grid.x_p, y in grid.y_p]
    q = [0.1 * cos(pi * y) * x for x in grid.x_p, y in grid.y_p]
    sxx, syy, sxy = similar(p), similar(p), similar(p)
    sigma_from_psi!(sxx, syy, sxy, p, q)
    U = [swirl * sin(pi * x) * cos(pi * y) for x in grid.x_u, y in grid.y_p]
    U[1, :] .= 0.0
    U[Nx + 1, :] .= 0.0
    V = [-swirl * cos(pi * x) * sin(pi * y) + 0.05 * x * y * (1 - y) for x in grid.x_p, y in grid.y_v]
    V[:, 1] .= 0.0
    V[:, Ny + 1] .= 0.0
    return FSIState(U, V, phi, c, sxx, syy, sxy)
end

_cd_copy(s::FSIState) = FSIState(copy(s.U), copy(s.V), copy(s.phi), copy(s.resource),
                                 copy(s.sigma_xx), copy(s.sigma_yy), copy(s.sigma_xy))
_cd_fields(s::FSIState) = (s.U, s.V, s.phi, s.resource, s.sigma_xx, s.sigma_yy, s.sigma_xy)
_cd_same(a::FSIState, b::FSIState) = all(isequal(x, y) for (x, y) in zip(_cd_fields(a), _cd_fields(b)))
_cd_cache(work) = (copy(work.predictor_corrector.psi_p), copy(work.predictor_corrector.psi_q),
                   work.predictor_corrector.psi_valid, work.predictor_corrector.psi_reconstructions)

function _cd_refused(f)
    try
        f()
        return false
    catch e
        return e isa ArgumentError
    end
end

@testset "Closed domains: the configuration gate" begin
    models = _cd_models(1 / 6)
    lid = ClosedDomainBoundaryData(top_velocity=1.0)
    build(m; models=models, boundary=lid) = build_imex_context(m, models; numerics=_cd_numerics(boundary))
    # Cavities and x-periodic channels between walls, square cells, Nx, Ny >= 3.
    for (Lx, Ly, Nx, Ny, periodic_x) in ((1.0, 1.0, 3, 3, false), (1.0, 1.0, 12, 12, false), (2.0, 1.0, 12, 6, false),
                                         (0.5, 1.0, 3, 6, false), (1.0, 1.0, 6, 6, true), (0.375, 1.0, 3, 8, true))
        context = build(_cd_metrics(Lx, Ly, Nx, Ny; periodic_x=periodic_x)[2])
        @test context.scheme_operators isa ClassifiedMACOperators
        @test isempty(context.scheme_operators.pressure_faces)
    end
    # Anisotropic cells, too few cells, a non-uniform grid, periodicity in y.
    @test _cd_refused(() -> build(_cd_metrics(1.0, 1.0, 5, 6)[2]))
    @test _cd_refused(() -> build(_cd_metrics(2 / 3, 1.0, 2, 3)[2]))
    @test _cd_refused(() -> build(_cd_metrics(1.0, 0.4, 5, 2)[2]))
    @test _cd_refused(() -> build(_cd_metrics(1.0, 1.0, 6, 6; stretch_y=:chebyshev_edges)[2]))
    @test _cd_refused(() -> build(_cd_metrics(1.0, 1.0, 6, 6; periodic_y=true)[2]))
    err = try build(_cd_metrics(1.0, 1.0, 5, 6)[2]); nothing catch e; e end
    @test err isa ArgumentError && occursin("square", err.msg) && occursin("cavity", err.msg)
    # Growth is refused: no fluid crosses the walls.
    growing = FSIModels(growth_source=SaturatingResourceGrowth(0.5, 1.0), viscosity=ConstantViscosity(0.1),
                        diffusivity=ConstantDiffusivity(0.05), phase_field_method=PirozzoliUWCDIPhaseField(6))
    err = try build(_cd_metrics(1.0, 1.0, 6, 6)[2]; models=growing); nothing catch e; e end
    @test err isa ArgumentError && occursin("NoGrowth", err.msg)
    # Data that do not fit the grid or its periodicity.
    _, cavity = _cd_metrics(1.0, 1.0, 6, 6)
    _, channel = _cd_metrics(1.0, 1.0, 6, 6; periodic_x=true)
    @test _cd_refused(() -> build(channel; boundary=ClosedDomainBoundaryData(left_velocity=1.0)))
    @test _cd_refused(() -> build(channel; boundary=ClosedDomainBoundaryData(resource_right=Dirichlet(1.0))))
    @test_throws DimensionMismatch build(cavity; boundary=ClosedDomainBoundaryData(top_velocity=ones(6)))
    @test_throws DimensionMismatch build(channel; boundary=ClosedDomainBoundaryData(top_velocity=ones(7)))
    @test_throws DimensionMismatch build(cavity; boundary=ClosedDomainBoundaryData(left_velocity=ones(6)))
    @test_throws DimensionMismatch build(cavity; boundary=ClosedDomainBoundaryData(resource_left=Dirichlet(ones(7))))
    @test build(cavity; boundary=ClosedDomainBoundaryData(top_velocity=ones(7), resource_left=Dirichlet(ones(6)))) isa IMEXContext
    @test build(channel; boundary=ClosedDomainBoundaryData(bottom_velocity=ones(6))) isa IMEXContext
    # Inadmissible data are refused on construction, not modified.
    @test_throws ArgumentError ClosedDomainBoundaryData(top_velocity=NaN)
    @test_throws ArgumentError ClosedDomainBoundaryData(top_velocity="fast")
    @test_throws ArgumentError ClosedDomainBoundaryData(left_velocity=[1.0, Inf])
    @test_throws ArgumentError ClosedDomainBoundaryData(resource_top=Dirichlet(-1.0))
    @test_throws ArgumentError ClosedDomainBoundaryData(resource_top=Neumann(0.5))
    @test_throws ArgumentError ClosedDomainBoundaryData(resource_bottom=AdvectiveOutflow(1.0))
    @test_throws ArgumentError ClosedDomainBoundaryData(resource_source=-1.0)
end

@testset "Closed domains: boundary conditions derived from the scheme data" begin
    _, cavity = _cd_metrics(1.0, 1.0, 6, 6)
    _, channel = _cd_metrics(1.0, 1.0, 6, 6; periodic_x=true)
    boundary = ClosedDomainBoundaryData(top_velocity=1.0, resource_bottom=Dirichlet(0.5))
    bcs = closed_domain_boundary_conditions(boundary, cavity)
    @test bcs.U.top === Dirichlet(nothing) && bcs.U.bottom === Dirichlet(nothing)
    @test bcs.U.left === Dirichlet(0.0) && bcs.U.right === Dirichlet(0.0)
    @test bcs.V.left === Dirichlet(nothing) && bcs.V.top === Dirichlet(0.0)
    @test bcs.resource.bottom === Dirichlet(nothing) && bcs.resource.top === Neumann(0.0)
    @test bcs.phi.left === Neumann(0.0) && bcs.correction.top === Neumann(0.0) && bcs.sigma.xy.right === Neumann(0.0)
    periodic = closed_domain_boundary_conditions(boundary, channel)
    @test periodic.U.left === Periodic() && periodic.U.bottom === Dirichlet(nothing) && periodic.V.top === Dirichlet(0.0)
    # Explicit boundary conditions must be the derived ones.
    models = _cd_models(1 / 6)
    numerics = _cd_numerics(boundary)
    @test build_imex_context(cavity, bcs, models; numerics=numerics).scheme_operators isa ClassifiedMACOperators
    @test _cd_refused(() -> build_imex_context(cavity, periodic, models; numerics=numerics))
    neumann = closed_domain_boundary_conditions(ClosedDomainBoundaryData(top_velocity=1.0), cavity)
    err = try build_imex_context(cavity, neumann, models; numerics=numerics); nothing catch e; e end
    @test err isa ArgumentError && occursin("bottom boundary condition of resource", err.msg)
    @test _cd_refused(() -> build_imex_context(cavity, bcs, models;
                                               numerics=_cd_numerics(OpenChannelBoundaryData())))
end

@testset "Closed domains: the gauge of the stage systems, the initialization and the pressure" begin
    N = 8
    grid, metrics = _cd_metrics(1.0, 1.0, N, N)
    context = _cd_context(metrics, _cd_models(1 / N), ClosedDomainBoundaryData(top_velocity=_cd_smooth_lid(1.0)))
    ops = context.scheme_operators
    nc = N * N
    work = allocate_imex_workspace(metrics)
    state = _cd_disk_state(grid)
    initial = classified_velocity_vector(ops, state.U, state.V)
    @test maximum(abs, ops.D * initial) > 0.01                      # the swirl is not solenoidal
    result = make_velocity_compatible!(state, context, work)
    u0 = classified_velocity_vector(ops, state.U, state.V)
    @test result.constraint_linf <= 1e-13
    # The M-orthogonal projection: the correction is orthogonal to ker D.
    M = Diagonal(ops.velocity_mass)
    @test abs(dot(initial .- u0, M * u0)) <= 1e-14 * dot(u0, M * u0)
    reports = PredictorCorrectorStepReport[]
    t, dt = 0.0, 0.02
    for n in 1:6
        push!(reports, integrate_step!(state, t, dt, context, work))
        t += dt
    end
    for r in reports
        @test haskey(r.ledger, :gauge_multiplier)
        @test all(abs.(r.ledger.gauge_multiplier) .<= 1e-14)
        @test r.constraint_linf <= 1e-12 && r.provisional_constraint_linf <= 1e-12
    end
    # The diagnostic pressure has <1, p>_W = 0 and solves D H p = D (E + L u),
    # checked against a dense bordered solve built from the tendencies.
    p = diagnostic_pressure(state, t, context, work)
    @test abs(sum(ops.cell_volume .* vec(p))) <= 1e-14 * maximum(abs, p)
    cache = predictor_corrector_cache(work)
    tend = predictor_corrector_tendencies(state.phi, cache.psi_p, cache.psi_q, state.resource, state.U, state.V, t, context)
    K = [Matrix(tend.D * tend.H) ones(nc); transpose(tend.cell_volume) 0.0]
    dense = (K \ vcat(tend.D * (tend.E .+ tend.L * tend.u), 0.0))[1:nc]
    @test maximum(abs, vec(p) .- dense) <= 1e-10 * maximum(abs, dense)
    # Incompatible data are refused before any solve and never absorbed by
    # the multiplier: in the stage systems and in the pressure.
    bad = zeros(nc)
    bad[3] = 1e-6
    err = try _CD._pc_saddle_solve(ops, tend.L, dt, dt, tend.u, bad); nothing catch e; e end
    @test err isa ArgumentError && occursin("Incompatible divergence data", err.msg)
    err = try _CD._pc_pressure_solve(ops, ones(nc), zeros(ops.nfree), (zeros(nc), zeros(nc))); nothing catch e; e end
    @test err isa ArgumentError && occursin("does not absorb incompatible data", err.msg)
    # A non-zero normal velocity on a wall is refused by the step and by the
    # pressure; the initialization replaces the velocity and sets it to zero.
    leaking = _cd_copy(state)
    leaking.U[1, 3] = 1e-3
    @test_throws ArgumentError integrate_step!(leaking, t, dt, context, work)
    @test_throws ArgumentError diagnostic_pressure(leaking, t, context, work)
    leaking.V[2, N + 1] = -1e-3
    make_velocity_compatible!(leaking, context, allocate_imex_workspace(metrics))
    @test iszero(leaking.U[1, :]) && iszero(leaking.V[:, N + 1])
end

@testset "Closed domains: one sample of the wall data per evaluation, used by every operator" begin
    # Channel between a wall at rest and a wall moving with speed s(t), with
    # the Couette profile u = s(t) y. The viscous operator with its affine load
    # and the velocity gradient of the log kinematics reproduce this profile
    # exactly only if they use the wall value at the evaluation time.
    times = Float64[]
    speed(t) = 0.5 + 0.3 * sin(3t)
    top(x, t) = (push!(times, t); speed(t))
    Nx, Ny = 3, 6
    grid, metrics = _cd_metrics(0.5, 1.0, Nx, Ny; periodic_x=true)
    models = _cd_models(1 / Ny; viscosity=ConstantViscosity(0.1))
    context = _cd_context(metrics, models, ClosedDomainBoundaryData(top_velocity=top))
    t = 0.37
    Z = zeros(Nx, Ny)
    U = [speed(t) * y for x in grid.x_u, y in grid.y_p]
    V = zeros(Nx, Ny + 1)
    F = _CD._pc_freeze(Z, Z, Z, ones(Nx, Ny), U, V, t, context)
    @test times == fill(t, Nx)                                     # each vertex of the side once
    @test F.samples.top_velocity == fill(speed(t), Nx + 1)
    @test F.bc_U.top.value === F.samples.top_velocity              # the convection and the gradient
    @test F.viscous_load == classified_viscous_affine_load(
        context.scheme_operators, F.nu, zeros(context.scheme_operators.nprescribed),
        classified_tangential_traces(context.scheme_operators; top=fill(speed(t), Nx)))
    @test maximum(abs, F.Lu .+ F.viscous_load) <= 1e-13            # L u + l = 0
    @test maximum(abs, F.Jq .- speed(t)) <= 1e-13 && maximum(abs, F.Jp) <= 1e-13
    @test maximum(abs, F.E .- F.viscous_load) <= 1e-15             # no convection, no stress
    # Every product of the convection with a tangential wall value contains a
    # zero normal velocity: the convection does not depend on the wall data.
    other = BoundaryConditionSetup(Periodic(), Periodic(), Dirichlet(fill(7.0, Nx + 1)), Dirichlet(fill(-3.0, Nx + 1)))
    @test isequal(conservative_convection(U, V, metrics, F.bc_U, F.bc_V), conservative_convection(U, V, metrics, other, F.bc_V))
    # In a step the data are sampled at t^n and t^{n+1} only.
    state = FSIState(copy(U), copy(V), copy(Z), ones(Nx, Ny), ones(Nx, Ny), ones(Nx, Ny), zeros(Nx, Ny))
    empty!(times)
    dt = 0.01
    integrate_step!(state, t, dt, context, allocate_imex_workspace(metrics))
    @test times == vcat(fill(t, Nx), fill(t + dt, Nx))
end

@testset "Closed domains: the corner convention of a lid" begin
    N = 6
    h = 1 / N
    grid, metrics = _cd_metrics(1.0, 1.0, N, N)
    models = _cd_models(h)
    # Lids that differ only at the two corner vertices, and left walls that
    # differ only at theirs.
    corners = (0.0, 1.0, -2.5)
    contexts = [_cd_context(metrics, models, ClosedDomainBoundaryData(
        top_velocity=vcat(c, fill(1.0, N - 1), c), left_velocity=vcat(-c, zeros(N - 1), 2c))) for c in corners]
    state = _cd_disk_state(grid)
    make_velocity_compatible!(state, contexts[1], allocate_imex_workspace(metrics))
    p = [0.3 * sin(pi * x) * y for x in grid.x_p, y in grid.y_p]
    q = [0.2 * x * y for x in grid.x_p, y in grid.y_p]
    F = [_CD._pc_freeze(state.phi, p, q, state.resource, state.U, state.V, 0.2, context) for context in contexts]
    for k in 2:3
        @test F[k].samples.top_velocity[[1, N + 1]] == [corners[k], corners[k]]
        @test isequal(F[k].L, F[1].L)
        @test isequal(F[k].viscous_load, F[1].viscous_load)        # no unknown at a corner vertex
        @test isequal(F[k].E, F[1].E)                              # nor in the convection
        @test isequal(F[k].R, F[1].R) && isequal(F[k].A, F[1].A) && isequal(F[k].s, F[1].s)
        changed = findall((F[k].Jp .!= F[1].Jp) .| (F[k].Jq .!= F[1].Jq))
        @test !isempty(changed)
        @test all(in((CartesianIndex(1, 1), CartesianIndex(1, N), CartesianIndex(N, N))), changed)
    end
    # The corner cell takes the mean of the two vertex values of its wall face.
    du_dy = velocity_gradient(state.U, state.V, metrics, F[3].bc_U, F[3].bc_V)[2]
    centre = (state.U[N, N] + state.U[N + 1, N]) / 2
    @test du_dy[N, N] ≈ ((1.0 + corners[3]) / 2 - centre) / (h / 2) rtol=1e-14
    # A uniform lid given as a number takes its value at the corners, as the
    # Dirichlet number of the four-stage scheme does; a lid L(x) R(t) with
    # L(0) = L(1) = 0 is continuous with the fixed side walls.
    uniform = _CD._pc_freeze(state.phi, p, q, state.resource, state.U, state.V, 0.2,
                             _cd_context(metrics, models, ClosedDomainBoundaryData(top_velocity=1.0)))
    @test uniform.samples.top_velocity == ones(N + 1)
    smooth = _CD._pc_freeze(state.phi, p, q, state.resource, state.U, state.V, 0.2,
                            _cd_context(metrics, models, ClosedDomainBoundaryData(top_velocity=_cd_smooth_lid(1.0))))
    @test smooth.samples.top_velocity[[1, N + 1]] == [0.0, 0.0] && all(>(0), smooth.samples.top_velocity[2:N])
end

@testset "Closed domains: plane Couette flow of a fluid and of an elastic solid" begin
    Nx, Ny = 3, 6
    grid, metrics = _cd_metrics(0.5, 1.0, Nx, Ny; periodic_x=true)
    couette = [y for x in grid.x_u, y in grid.y_p]
    shear(phi0) = FSIState(copy(couette), zeros(Nx, Ny + 1), fill(phi0, Nx, Ny), ones(Nx, Ny),
                           ones(Nx, Ny), ones(Nx, Ny), zeros(Nx, Ny))
    # Fluid: the profile u = y between a wall at rest and a wall of unit speed
    # is a steady discrete solution; it is kept to rounding.
    context = _cd_context(metrics, _cd_models(1 / Ny; viscosity=ConstantViscosity(0.1)),
                          ClosedDomainBoundaryData(top_velocity=1.0))
    work = allocate_imex_workspace(metrics)
    state = shear(0.0)
    make_velocity_compatible!(state, context, work)
    for n in 1:40
        integrate_step!(state, (n - 1) * 0.05, 0.05, context, work)
    end
    @test maximum(abs, state.U .- couette) <= 1e-13 && maximum(abs, state.V) <= 1e-14
    @test maximum(abs, diagnostic_pressure(state, 2.0, context, work)) <= 1e-13
    # Elastic solid filling the channel (phi = 1), at rest in the reference
    # state: the stress is uniform, the velocity stays the Couette profile and
    # B(t) = [1 + t^2 t; t 1]. Heun's method for the log tensor is second order.
    models = _cd_models(1 / Ny; viscosity=ConstantViscosity(0.1), elastic=LinearInternalTensorStress(2.0))
    context = _cd_context(metrics, models, ClosedDomainBoundaryData(top_velocity=1.0))
    errors = Float64[]
    for steps in (16, 32, 64)
        work = allocate_imex_workspace(metrics)
        state = shear(1.0)
        make_velocity_compatible!(state, context, work)
        dt = 1.0 / steps
        drift = 0.0
        for n in 1:steps
            report = integrate_step!(state, (n - 1) * dt, dt, context, work)
            @test report.non_spd_cells == 0
            drift = max(drift, maximum(abs, state.U .- couette), maximum(abs, state.V))
        end
        @test drift <= 1e-13
        @test maximum(state.sigma_xx) - minimum(state.sigma_xx) <= 1e-13
        @test maximum(abs, state.sigma_xx .* state.sigma_yy .- state.sigma_xy .^ 2 .- 1) <= 1e-13
        push!(errors, max(maximum(abs, state.sigma_xx .- 2), maximum(abs, state.sigma_xy .- 1),
                          maximum(abs, state.sigma_yy .- 1)))
    end
    ratios = errors[1:end-1] ./ errors[2:end]
    @test errors[1] <= 2e-3
    @test all(r -> 3.9 <= r <= 4.1, ratios)
end

# Channel of height 1 with oscillating walls, u(0, t) = sin(wt) and
# u(1, t) = cos(wt)/2: the time-periodic solution
# u = Re[(A e^{ky} + B e^{-ky}) e^{iwt}], k = sqrt(iw/nu).
const _CD_OSC = let nu = 0.1, w = 2pi
    k = sqrt(im * w / nu)
    AB = [1 1; exp(k) exp(-k)] \ [-im, 0.5 + 0im]
    (nu = nu, w = w, exact = (y, t) -> real((AB[1] * exp(k * y) + AB[2] * exp(-k * y)) * exp(im * w * t)))
end

function _cd_oscillating_channel(Ny)
    grid, metrics = _cd_metrics(3 / Ny, 1.0, 3, Ny; periodic_x=true)
    boundary = ClosedDomainBoundaryData(bottom_velocity=(x, t) -> sin(_CD_OSC.w * t),
                                        top_velocity=(x, t) -> cos(_CD_OSC.w * t) / 2)
    context = _cd_context(metrics, _cd_models(1 / Ny; viscosity=ConstantViscosity(_CD_OSC.nu)), boundary)
    U = [_CD_OSC.exact(y, 0.0) for x in grid.x_u, y in grid.y_p]
    state = FSIState(U, zeros(3, Ny + 1), zeros(3, Ny), ones(3, Ny), ones(3, Ny), ones(3, Ny), zeros(3, Ny))
    make_velocity_compatible!(state, context, allocate_imex_workspace(metrics))
    return grid, metrics, context, state
end

function _cd_run(state, context, metrics, T, steps)
    state = _cd_copy(state)
    work = allocate_imex_workspace(metrics)
    dt = T / steps
    for n in 1:steps
        integrate_step!(state, (n - 1) * dt, dt, context, work)
    end
    return state
end

@testset "Closed domains: a time-dependent moving wall" begin
    T = 0.5
    # Fixed grid: second order in time against the semi-discrete solution,
    # computed with RK4 on du/dt = P (E(t) + L u), P the M-orthogonal
    # projector onto ker D in the mean-zero gauge. Wall data sampled at other
    # times than t^n and t^{n+1} would reduce the order.
    grid, metrics, context, initial = _cd_oscillating_channel(8)
    ops = context.scheme_operators
    nc = 3 * 8
    D, H = Matrix(ops.D), Matrix(ops.H)
    K = [D * H ones(nc); transpose(ops.cell_volume) 0.0]
    project(w) = w .- H * (K \ vcat(D * w, 0.0))[1:nc]
    Z = zeros(3, 8)
    function rate(u, t)
        U = zeros(4, 8)
        V = zeros(3, 9)
        classified_velocity_arrays!(U, V, ops, u)
        F = predictor_corrector_tendencies(Z, Z, Z, initial.resource, U, V, t, context)
        return project(F.E .+ F.L * u)
    end
    u = classified_velocity_vector(ops, initial.U, initial.V)
    substeps = 1024
    h = T / substeps
    for n in 0:(substeps - 1)
        t = n * h
        k1 = rate(u, t)
        k2 = rate(u .+ (h / 2) .* k1, t + h / 2)
        k3 = rate(u .+ (h / 2) .* k2, t + h / 2)
        k4 = rate(u .+ h .* k3, t + h)
        u = u .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    errors = [maximum(abs, classified_velocity_vector(ops, s.U, s.V) .- u)
              for s in (_cd_run(initial, context, metrics, T, m) for m in (16, 32, 64))]
    @test errors[1] <= 1.5e-3
    @test all(r -> 3.9 <= r <= 4.1, errors[1:end-1] ./ errors[2:end])
    # Against the exact solution with a small step, on two grids. The errors
    # are measured values (the wall rows have no derived global rate here).
    spatial = map((16, 32)) do Ny
        grid, metrics, context, initial = _cd_oscillating_channel(Ny)
        s = _cd_run(initial, context, metrics, T, 512)
        @test maximum(abs, s.V) <= 1e-13
        maximum(abs, s.U .- [_CD_OSC.exact(y, T) for x in grid.x_u, y in grid.y_p])
    end
    @test spatial[1] <= 0.03 && spatial[2] <= 0.008
    @test spatial[1] / spatial[2] >= 3
end

@testset "Closed domains: rejection, retry and atomic commit" begin
    N = 6
    grid, metrics = _cd_metrics(1.0, 1.0, N, N)
    models = _cd_models(1 / N)
    context = _cd_context(metrics, models, ClosedDomainBoundaryData(top_velocity=_cd_smooth_lid(1.0)))
    work = allocate_imex_workspace(metrics)
    state = _cd_disk_state(grid; swirl=0.8)
    make_velocity_compatible!(state, context, work)
    integrate_step!(state, 0.0, 1e-3, context, work)              # fills the log cache
    reference = _cd_copy(state)
    cache = _cd_cache(work)
    # First test: rejected before any evaluation.
    cfl_rate = transport_cfl_number(state.U, state.V, 1.0, metrics)
    err = try integrate_step!(state, 1e-3, 2 / cfl_rate, context, work); nothing catch e; e end
    @test err isa InadmissibleTimeStep && err.stage == 1
    @test _cd_same(state, reference) && _cd_cache(work) == cache
    # Retry by halving equals a direct step at the accepted size.
    dt = 1.9 / cfl_rate
    direct_work = deepcopy(work)
    retried = _cd_copy(state)
    report, dt_taken, rejections = integrate_step_admissible!(retried, 1e-3, dt, context, work)
    @test rejections >= 1 && dt_taken == dt / 2^rejections
    direct = _cd_copy(reference)
    direct_report = integrate_step!(direct, 1e-3, dt_taken, context, direct_work)
    @test _cd_same(direct, retried)
    @test isequal(direct_report.ledger, report.ledger)
    # Second test: from rest, a fast lid produces a provisional velocity that
    # violates the Courant condition; nothing is committed.
    times = Float64[]
    fast = _cd_context(metrics, models, ClosedDomainBoundaryData(top_velocity=(x, t) -> (push!(times, t); 400.0)))
    fast_work = allocate_imex_workspace(metrics)
    rest = _cd_disk_state(grid; swirl=0.0)
    rest.V .= 0.0
    make_velocity_compatible!(rest, fast, fast_work)
    rest_reference = _cd_copy(rest)
    err = try integrate_step!(rest, 0.0, 0.2, fast, fast_work); nothing catch e; e end
    @test err isa InadmissibleTimeStep && err.stage == 2 && err.cfl > 1
    @test _cd_same(rest, rest_reference)
    @test !fast_work.predictor_corrector.psi_valid
    @test times == fill(0.0, N + 1)                               # only the evaluation at t^n
    report, dt_taken, rejections = integrate_step_admissible!(rest, 0.0, 0.2, fast, fast_work)
    @test rejections >= 1 && report.provisional_transport_cfl <= 1 && dt_taken == 0.2 / 2^rejections
end

@testset "Closed domains: an elastic disk in a lid-driven cavity" begin
    # Smooth lid, resource with Dirichlet data on the bottom wall, a volume
    # source and consumption. The walls carry no flux of the indicator or of
    # the mixture, and none of the resource except by diffusion through the
    # Dirichlet wall; the indicator is conserved to rounding.
    N = 12
    grid, metrics = _cd_metrics(1.0, 1.0, N, N)
    boundary = ClosedDomainBoundaryData(top_velocity=_cd_smooth_lid(1.0; tau=0.1),
                                        resource_bottom=Dirichlet((x, t) -> 1.0 + 0.5 * sin(pi * x)),
                                        resource_source=(x, y, t) -> 0.2 * y)
    context = _cd_context(metrics, _cd_models(1 / N), boundary)
    ops = context.scheme_operators
    work = allocate_imex_workspace(metrics)
    state = _cd_disk_state(grid)
    make_velocity_compatible!(state, context, work)
    phase0 = sum(ops.cell_volume .* vec(state.phi))
    t = 0.0
    for n in 1:25
        rate = transport_cfl_number(state.U, state.V, 1.0, metrics)
        report, dt, _ = integrate_step_admissible!(state, t, min(0.02, 0.5 / rate), context, work)
        t += dt
        @test report.theta == 0.5
        @test 0 <= report.minimum_phi && report.maximum_phi <= 1
        @test 0 <= report.minimum_provisional_phi && report.maximum_provisional_phi <= 1
        @test report.minimum_resource >= 0 && report.minimum_provisional_resource >= 0
        @test report.constraint_linf <= 1e-12 && report.provisional_constraint_linf <= 1e-12
        @test report.non_spd_cells == 0
        for defect in (report.phase_balance_defect, report.complement_balance_defect, report.mixture_balance_defect)
            @test abs(defect) <= 1e-14
        end
        @test abs(report.resource_balance_defect) <= 1e-13
        ledger = report.ledger
        @test ledger.mixture_outflow == (0.0, 0.0, 0.0) && ledger.growth_production == (0.0, 0.0, 0.0)
        @test ledger.phase_outflow == (0.0, 0.0) && ledger.phase_production == (0.0, 0.0)
        @test ledger.resource_advective_outflow == (0.0, 0.0) && ledger.resource_diffusive_outlet == (0.0, 0.0)
        @test all(!iszero, ledger.resource_diffusive_wall) && all(>(0), ledger.resource_source)
        @test all(abs.(ledger.gauge_multiplier) .<= 1e-14)
        change = ledger.resource_integral[2] - ledger.resource_integral[1]
        @test abs(change - dt * sum(ledger.weights .* (ledger.resource_source .- ledger.consumption .-
                                                       ledger.resource_diffusive_wall))) <= 1e-13
    end
    @test abs(sum(ops.cell_volume .* vec(state.phi)) - phase0) <= 1e-13
    @test t > 0.3 && maximum(abs, state.U) > 0.05
    p = diagnostic_pressure(state, t, context, work)
    @test all(isfinite, p) && abs(sum(ops.cell_volume .* vec(p))) <= 1e-14 * maximum(abs, p)
    # The impulsive lid (unit speed from t = 0) runs on the same configuration;
    # no order is claimed for it.
    impulsive = _cd_context(metrics, _cd_models(1 / N), ClosedDomainBoundaryData(top_velocity=1.0))
    work = allocate_imex_workspace(metrics)
    state = _cd_disk_state(grid; swirl=0.0)
    make_velocity_compatible!(state, impulsive, work)
    t = 0.0
    for n in 1:5
        report, dt, _ = integrate_step_admissible!(state, t, 0.01, impulsive, work)
        t += dt
        @test report.constraint_linf <= 1e-12 && report.non_spd_cells == 0
        @test 0 <= report.minimum_phi && report.maximum_phi <= 1
    end
end

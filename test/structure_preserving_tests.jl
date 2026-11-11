using Test
using LinearAlgebra
using EulerianFSI
using EulerianFSI.LogStructureTensor
using EulerianFSI.Operators
using EulerianFSI.BoundaryConditions: boundary_value

function box_setup(N; periodic=false)
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=periodic, periodic_y=periodic)
    bc = periodic ? BoundaryConditionSetup(Periodic(), Periodic(), Periodic(), Periodic()) :
         BoundaryConditionSetup(Neumann(0.0), Neumann(0.0), Neumann(0.0), Neumann(0.0))
    return grid, metrics, bc
end

"""Face velocities from a nodal stream function (discretely solenoidal)."""
function stream_velocity(psi_node, metrics)
    Nx, Ny = metrics.Nx, metrics.Ny
    U = zeros(Nx + 1, Ny)
    V = zeros(Nx, Ny + 1)
    for j in 1:Ny, i in 1:(Nx + 1)
        U[i, j] = (psi_node[i, j + 1] - psi_node[i, j]) / metrics.dy_c[j]
    end
    for j in 1:(Ny + 1), i in 1:Nx
        V[i, j] = -(psi_node[i + 1, j] - psi_node[i, j]) / metrics.dx_c[i]
    end
    return U, V
end

"""Compactly supported rotation in the unit box, vanishing on the walls."""
function rotation_stream_function(N)
    xn = range(0.0, 1.0; length=N + 1)
    psi = [let r2 = (x - 0.5)^2 + (y - 0.5)^2; pi * r2 * exp(-r2 / 0.08) end for x in xn, y in xn]
    psi .-= psi[1, 1]
    for i in 1:(N + 1)
        psi[i, 1] = psi[i, end] = psi[1, i] = psi[end, i] = 0.0
    end
    return psi
end

@testset "Log structure tensor: unimodular exponential and logarithm" begin
    for (p, q) in ((0.0, 0.0), (0.3, -0.2), (1.7, 0.4), (-4.0, 2.5), (1e-9, 3e-10))
        sxx, syy, sxy = sigma_from_psi(p, q)
        S = [sxx sxy; sxy syy]
        @test abs(det(S) - 1.0) <= 1e-12 * max(1.0, opnorm(S)^2)
        @test minimum(eigvals(Symmetric(S))) > 0.0
        @test S ≈ exp([p q; q -p]) rtol=1e-12
        p2, q2 = psi_from_sigma(sxx, syy, sxy)
        @test p2 ≈ p atol=1e-11
        @test q2 ≈ q atol=1e-11
    end
    @test_throws DomainError psi_from_sigma(1.0, -1.0, 0.0)
    p, q = psi_from_sigma(4.0, 1.0, 0.0)
    @test p ≈ log(2.0) atol=1e-14
    @test abs(q) <= 1e-15

    # Floating-point reconstruction: the determinant error grows like
    # eps exp(2r), and the components remain SPD well below r ~ 18.
    for r in (5.0, 10.0, 14.0)
        for k in 1:64
            theta = 2pi * k / 64 + 0.1
            sxx, syy, sxy = sigma_from_psi(r * cos(theta), r * sin(theta))
            determinant = sxx * syy - sxy^2
            @test abs(determinant - 1.0) <= 4 * eps(Float64) * exp(2r)
            @test determinant > 0.0 && sxx > 0.0 && syy > 0.0
        end
    end
end

"""Integrate dPsi/dt = K(Psi, L(t)) pointwise with SSPRK(2,2)."""
function integrate_log_ode(p0, q0, Lfun, T, n)
    dt = T / n
    p, q = p0, q0
    for k in 0:(n - 1)
        L1 = Lfun(k * dt)
        k1p, k1q = log_kinematic_tendency(p, q, L1[1, 1], L1[1, 2], L1[2, 1], L1[2, 2])
        p2, q2 = p + dt * k1p, q + dt * k1q
        L2 = Lfun((k + 1) * dt)
        k2p, k2q = log_kinematic_tendency(p2, q2, L2[1, 1], L2[1, 2], L2[2, 1], L2[2, 2])
        p, q = 0.5 * p + 0.5 * (p2 + dt * k2p), 0.5 * q + 0.5 * (q2 + dt * k2q)
    end
    return p, q
end

@testset "Log structure tensor: homogeneous kinematics against exact solutions" begin
    S0 = Symmetric([1.3 0.4; 0.4 (1 + 0.16) / 1.3])
    p0, q0 = psi_from_sigma(S0[1, 1], S0[2, 2], S0[1, 2])
    cases = (
        [0.0 -2pi; 2pi 0.0],      # rigid rotation
        [0.0 1.0; 0.0 0.0],       # simple shear
        [0.7 0.0; 0.0 -0.7],      # isochoric extension
        [1.2 0.5; -0.3 0.4],      # general gradient with nonzero trace
    )
    for L in cases
        F = exp(L - 0.5 * tr(L) * I)
        Sexact = F * Matrix(S0) * F'
        errors = Float64[]
        for n in (50, 100, 200, 400)
            p, q = integrate_log_ode(p0, q0, t -> L, 1.0, n)
            sxx, syy, sxy = sigma_from_psi(p, q)
            @test abs(sxx * syy - sxy^2 - 1.0) <= 1e-12 * max(1.0, (sxx + syy)^2)
            @test minimum(eigvals(Symmetric([sxx sxy; sxy syy]))) > 0.0
            push!(errors, opnorm([sxx sxy; sxy syy] - Sexact) / opnorm(Sexact))
        end
        orders = log2.(errors[1:(end - 1)] ./ errors[2:end])
        @test maximum(errors) < 1e-12 || all(orders .> 1.9)
    end
end

@testset "Log structure tensor: boundary data" begin
    grid, metrics, _ = box_setup(4)
    nf = BoundaryConditionSetup(Neumann(0.0), Neumann(0.0), Neumann(0.0), Neumann(0.0))
    sxx = BoundaryConditionSetup(Neumann(0.0), Neumann(0.0), Neumann(0.0), Dirichlet(2.0))
    syy = BoundaryConditionSetup(Neumann(0.0), Neumann(0.0), Neumann(0.0), Dirichlet(0.5))
    sxy = BoundaryConditionSetup(Neumann(0.0), Neumann(0.0), Neumann(0.0), Dirichlet(0.0))
    bc_p, bc_q = psi_boundary_conditions((xx=sxx, yy=syy, xy=sxy), metrics)
    @test bc_p.left isa Neumann && bc_q.bottom isa Neumann
    @test bc_p.top isa Dirichlet && bc_q.top isa Dirichlet
    @test all(boundary_value(bc_p.top, i) ≈ log(2.0) for i in 1:4)
    @test all(abs(boundary_value(bc_q.top, i)) <= 1e-15 for i in 1:4)
    mixed = BoundaryConditionSetup(Neumann(0.0), Neumann(0.0), Neumann(0.0), Neumann(0.0))
    @test_throws ArgumentError psi_boundary_conditions((xx=sxx, yy=mixed, xy=sxy), metrics)
    @test_throws ArgumentError psi_boundary_conditions(
        (xx=BoundaryConditionSetup(Neumann(1.0), Neumann(0.0), Neumann(0.0), Neumann(0.0)), yy=nf, xy=nf), metrics,
    )
end

@testset "Log structure tensor: Koren transport operator" begin
    # A constant field is a steady state of a discretely solenoidal velocity.
    N = 32
    grid, metrics, bc = box_setup(N)
    U, V = stream_velocity(rotation_stream_function(N), metrics)
    @test maximum(abs, log_tensor_advection(fill(0.7, N, N), U, V, metrics, bc)) <= 1e-11

    # Order of the semi-discrete operator for a smooth periodic profile.
    pbc = BoundaryConditionSetup(Periodic(), Periodic(), Periodic(), Periodic())
    function operator_error(Nx)
        g = generate_grid(1.0, 1.0, Nx, 4; stretch_x=:uniform, stretch_y=:uniform)
        m = build_mesh_metrics(g; periodic_x=true, periodic_y=true)
        q = [sin(2pi * x) for x in g.x_p, y in g.y_p]
        r = log_tensor_advection(q, ones(Nx + 1, 4), zeros(Nx, 5), m, pbc)
        exact = [-2pi * cos(2pi * x) for x in g.x_p, y in g.y_p]
        return sum(abs, r .- exact) / length(r)
    end
    @test log2(operator_error(32) / operator_error(64)) >= 1.8

    # Local maximum principle of one forward-Euler step under the transport CFL.
    U, V = stream_velocity(rotation_stream_function(N), metrics)
    q = [((x - 0.5)^2 + (y - 0.7)^2 <= 0.15^2) ? 1.0 : -0.5 for x in grid.x_p, y in grid.y_p]
    rate = maximum((abs(U[i, j]) + abs(U[i + 1, j])) / metrics.dx_c[i] +
                   (abs(V[i, j]) + abs(V[i, j + 1])) / metrics.dy_c[j] for i in 1:N, j in 1:N)
    dt = 1.0 / rate
    q1 = q .+ dt .* log_tensor_advection(q, U, V, metrics, bc)
    @test minimum(q1) >= -0.5 - 1e-12
    @test maximum(q1) <= 1.0 + 1e-12
end

# ==============================================================================
# StructurePreservingSSPIMEX2
# ==============================================================================

@testset "UWCDI boundedness with the realized-divergence source" begin
    # The source D_h v of the transport velocity itself keeps 0 <= phi <= 1 for
    # an arbitrary, non-solenoidal face velocity under the transport CFL bound.
    N = 32
    grid, metrics, bc = box_setup(N; periodic=true)
    model = PirozzoliUWCDIPhaseField(1.0)
    seed = Ref(12345)
    rnd() = (seed[] = (1103515245 * seed[] + 12345) % 2^31; seed[] / 2^31 - 0.5)
    U = [rnd() for i in 1:(N + 1), j in 1:N]
    U[end, :] .= U[1, :]
    V = [rnd() for i in 1:N, j in 1:(N + 1)]
    V[:, end] .= V[:, 1]
    disc() = [((x - 0.5)^2 + (y - 0.5)^2 <= 0.25^2) ? 1.0 : 0.0 for x in grid.x_p, y in grid.y_p]
    dt = 1.0 / transport_cfl_number(U, V, 1.0, metrics)
    phi = disc()
    lo, hi = 0.0, 1.0
    for n in 1:200
        phi = phi .+ dt .* phase_field_rhs(model, U, V, phi, divergence(U, V, metrics), metrics, bc)
        lo = min(lo, minimum(phi))
        hi = max(hi, maximum(phi))
    end
    @test lo >= -1e-13
    @test hi <= 1.0 + 1e-13

    # Twice the admissible step leaves the bounds.
    phi = disc()
    violated = false
    for n in 1:20
        phi = phi .+ (2dt) .* phase_field_rhs(model, U, V, phi, divergence(U, V, metrics), metrics, bc)
        violated |= minimum(phi) < -1e-10 || maximum(phi) > 1.0 + 1e-10
    end
    @test violated
end

function sp_cavity(N; scheme=StructurePreservingSSPIMEX2(), smooth=false)
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=false, periodic_y=false)
    wall = Dirichlet(0.0)
    nf = BoundaryConditionSetup(Neumann(0.0), Neumann(0.0), Neumann(0.0), Neumann(0.0))
    bcs = FSIBoundaryConditions(
        BoundaryConditionSetup(wall, wall, wall, Dirichlet(1.0)),
        BoundaryConditionSetup(wall, wall, wall, wall),
        nf, nf, (xx=nf, yy=nf, xy=nf),
    )
    models = FSIModels(
        viscosity=ConstantViscosity(0.01),
        tensor_relaxation=NoRelaxation(),
        elastic_stress=LinearInternalTensorStress(0.1),
        phase_field_method=PirozzoliUWCDIPhaseField(1.0),
    )
    numerics = IMEXNumerics(
        scheme=scheme,
        linear_solvers=LinearSolverOptions(velocity_method=:direct),
        structure_extension=GeometricStructureExtension(20.0, 4.0; safety_cutoff=0.0),
        projection_reltol=1e-13,
    )
    context = build_imex_context(metrics, bcs, models; numerics=numerics, use_projection_amg=false)
    work = allocate_imex_workspace(metrics)
    phi = smooth ?
        [0.5 * (1 + tanh((0.2 - hypot(x - 0.6, y - 0.5)) / 0.05)) for x in grid.x_p, y in grid.y_p] :
        [((x - 0.6)^2 + (y - 0.5)^2 <= 0.2^2) ? 1.0 : 0.0 for x in grid.x_p, y in grid.y_p]
    state = FSIState(zeros(N + 1, N), zeros(N, N + 1), phi, ones(N, N), ones(N, N), zeros(N, N))
    make_velocity_compatible!(state, context, work)
    return metrics, context, work, state
end

@testset "StructurePreservingSSPIMEX2: options" begin
    scheme = StructurePreservingSSPIMEX2()
    @test scheme.cfl_max == 1.0
    @test scheme.extension_strain_weight == 1.0
    @test !scheme.open_outlet
    @test IMEXNumerics().scheme isa FourStageIMEXFractionalStep
    @test_throws ArgumentError StructurePreservingSSPIMEX2(cfl_max=1.5)
    @test_throws ArgumentError StructurePreservingSSPIMEX2(max_rejections=-1)
    @test_throws ArgumentError StructurePreservingSSPIMEX2(extension_strain_weight=-1.0)
end

@testset "StructurePreservingSSPIMEX2: lid-driven cavity invariants" begin
    N = 24
    metrics, context, work, state = sp_cavity(N)
    mass0 = sum(state.phi[i, j] * metrics.dx_c[i] * metrics.dy_c[j] for i in 1:N, j in 1:N)
    for n in 1:30
        report = integrate_step!(state, (n - 1) * 0.01, 0.01, context, work)
        @test report isa StructurePreservingStepReport
        @test report.non_spd_cells == 0
        @test report.maximum_abs_sigma_determinant_error <= 1e-12
        @test report.minimum_phi >= -10 * eps(Float64)
        @test report.maximum_phi <= 1.0 + 10 * eps(Float64)
        @test report.maximum_divergence_residual <= 1e-9
        @test abs(report.biomass_balance_defect) <= 1e-13
        @test report.transport_cfl <= 1.0
        sp = work.structure_preserving
        @test report.maximum_log_tensor_norm == maximum(hypot.(sp.psi_p_n, sp.psi_q_n))
        @test 0.0 < report.maximum_log_tensor_norm < 18.0
    end
    mass = sum(state.phi[i, j] * metrics.dx_c[i] * metrics.dy_c[j] for i in 1:N, j in 1:N)
    @test abs(mass - mass0) <= 1e-8 * mass0
end

@testset "StructurePreservingSSPIMEX2: rejection and pressure history" begin
    N = 16
    metrics, context, work, state = sp_cavity(N)
    sp = work.structure_preserving
    @test sp.dt_history == 0.0
    integrate_step!(state, 0.0, 0.01, context, work)
    @test sp.dt_history == 0.01
    @test sp.potential_history == sp.stage_potential[3]
    history = copy(sp.potential_history)

    # A rejected step leaves the state and the history unchanged.
    sA = deepcopy(state)
    wA = deepcopy(work)
    dt_bad = 10.0 / transport_cfl_number(sA.U, sA.V, 1.0, metrics)
    @test_throws InadmissibleTimeStep integrate_step!(sA, 0.01, dt_bad, context, wA)
    for name in fieldnames(FSIState)
        @test getfield(sA, name) == getfield(state, name)
    end
    @test wA.structure_preserving.potential_history == history
    @test wA.structure_preserving.dt_history == 0.01

    # The accepted retry equals a direct step of the accepted size.
    report, dt_taken, rejections = integrate_step_admissible!(sA, 0.01, dt_bad, context, wA)
    @test rejections >= 1
    @test dt_taken < dt_bad
    @test report.transport_cfl <= 1.0
    @test wA.structure_preserving.dt_history == dt_taken
    sB = deepcopy(state)
    wB = deepcopy(work)
    integrate_step!(sB, 0.01, dt_taken, context, wB)
    for name in fieldnames(FSIState)
        @test getfield(sA, name) == getfield(sB, name)
    end
    @test wA.structure_preserving.potential_history == wB.structure_preserving.potential_history

    reset_pressure_history!(wA)
    @test wA.structure_preserving.dt_history == 0.0
    @test all(iszero, wA.structure_preserving.potential_history)
    sB.U[2:(end - 1), :] .+= 1e-3 .* [sin(i + 3j) for i in 2:N, j in 1:N]
    make_velocity_compatible!(sB, context, wB)
    @test wB.structure_preserving.dt_history == 0.0
end

@testset "StructurePreservingSSPIMEX2: unsupported closures are refused" begin
    N = 8
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=true)
    bc = BoundaryConditionSetup(Periodic(), Periodic(), Periodic(), Periodic())
    bcs = FSIBoundaryConditions(bc, bc, bc, bc, (xx=bc, yy=bc, xy=bc))
    state = FSIState(zeros(N + 1, N), zeros(N, N + 1), fill(0.5, N, N), ones(N, N), ones(N, N), zeros(N, N))
    numerics = IMEXNumerics(scheme=StructurePreservingSSPIMEX2())
    viscous = ConstantViscosity(0.01)
    uwcdi = PirozzoliUWCDIPhaseField(1.0)
    for models in (
        FSIModels(viscosity=viscous, tensor_relaxation=MaxwellRelaxation(1.0), phase_field_method=uwcdi),
        FSIModels(viscosity=viscous, phase_field_method=CurrentCDIPhaseField(4.0, 0.1)),
        FSIModels(phase_field_method=uwcdi),
    )
        context = build_imex_context(metrics, bcs, models; numerics=numerics, use_projection_amg=false)
        @test_throws ArgumentError integrate_step!(deepcopy(state), 0.0, 1e-3, context, allocate_imex_workspace(metrics))
    end
    numerics = IMEXNumerics(scheme=StructurePreservingSSPIMEX2(), structure_extension=IdentityOutsideStructure(1e-6))
    context = build_imex_context(metrics, bcs, FSIModels(viscosity=viscous, phase_field_method=uwcdi);
                                 numerics=numerics, use_projection_amg=false)
    @test_throws ArgumentError integrate_step!(deepcopy(state), 0.0, 1e-3, context, allocate_imex_workspace(metrics))
end

@testset "StructurePreservingSSPIMEX2: growth with open upper edge and biomass balance" begin
    # Biofilm on a no-slip lower wall in an x-periodic channel; the correction
    # potential vanishes on the upper edge, through which the projection
    # supplies the outflow required by the growth source.
    N = 16
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
    px = Periodic()
    wall = Dirichlet(0.0)
    bc_s = BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(1.0))
    bcs = FSIBoundaryConditions(
        BoundaryConditionSetup(px, px, wall, wall),
        BoundaryConditionSetup(px, px, wall, wall),
        BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(0.0)),
        BoundaryConditionSetup(px, px, Neumann(0.0), Neumann(0.0)),
        BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(1.0)),
        (xx=bc_s, yy=bc_s, xy=BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(0.0))),
    )
    models = FSIModels(
        growth_source=SaturatingResourceGrowth(0.5, 0.5),
        growth_tensor=IsotropicGrowthTensor(),
        viscosity=ConstantViscosity(0.05),
        diffusivity=ConstantDiffusivity(0.01),
        resource_consumption=SaturatingResourceConsumption(0.05, 0.5),
        tensor_relaxation=NoRelaxation(),
        elastic_stress=LinearInternalTensorStress(0.5),
        phase_field_method=PirozzoliUWCDIPhaseField(1.0),
    )
    numerics = IMEXNumerics(
        scheme=StructurePreservingSSPIMEX2(),
        linear_solvers=LinearSolverOptions(velocity_method=:direct, resource_method=:direct),
        structure_extension=GeometricStructureExtension(20.0, 4.0; safety_cutoff=0.0),
        projection_reltol=1e-12,
    )
    context = build_imex_context(metrics, bcs, models; numerics=numerics, use_projection_amg=false)
    work = allocate_imex_workspace(metrics)
    phi = [((x - 0.5)^2 + y^2 <= 0.3^2) ? 1.0 : 0.0 for x in grid.x_p, y in grid.y_p]
    state = FSIState(zeros(N + 1, N), zeros(N, N + 1), phi, ones(N, N), ones(N, N), ones(N, N), zeros(N, N))
    make_velocity_compatible!(state, context, work)
    mass0 = sum(state.phi[i, j] * metrics.dx_c[i] * metrics.dy_c[j] for i in 1:N, j in 1:N)
    ledger = 0.0
    t = 0.0
    for n in 1:20
        report, dt_taken, _ = integrate_step_admissible!(state, t, 0.01, context, work)
        t += dt_taken
        ledger += report.biomass_production_realized - report.biomass_boundary_outflow
        @test abs(report.biomass_balance_defect) <= 1e-13
        @test report.maximum_abs_sigma_determinant_error <= 1e-12
        @test report.non_spd_cells == 0
        @test report.minimum_phi >= -10 * eps(Float64)
        @test report.maximum_phi <= 1.0 + 10 * eps(Float64)
        @test report.maximum_divergence_residual <= 1e-9
    end
    mass = sum(state.phi[i, j] * metrics.dx_c[i] * metrics.dy_c[j] for i in 1:N, j in 1:N)
    @test mass > mass0
    @test abs((mass - mass0) - ledger) <= 1e-12 * max(1.0, mass0)
end

@testset "StructurePreservingSSPIMEX2: second-order temporal self-convergence" begin
    # Lid-driven cavity with a smooth elastic disc; successive differences of
    # solutions with dt = T/n, n = 10, 20, 40, 80, on a fixed mesh.
    function solve(n; T=0.2)
        _, context, work, state = sp_cavity(16; smooth=true)
        dt = T / n
        for k in 1:n
            integrate_step!(state, (k - 1) * dt, dt, context, work)
        end
        return state
    end
    solutions = [solve(n) for n in (10, 20, 40, 80)]
    for name in (:U, :phi, :sigma_xy)
        e = [maximum(abs, getfield(solutions[k], name) .- getfield(solutions[k + 1], name)) for k in 1:3]
        @test all(log2.(e[1:2] ./ e[2:3]) .> 1.85)
    end
end

function sp_channel(N; scheme, correction_top=Dirichlet(0.0), u_top=Dirichlet(0.0))
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
    px = Periodic()
    wall = Dirichlet(0.0)
    bc_s = BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(1.0))
    bcs = FSIBoundaryConditions(
        BoundaryConditionSetup(px, px, wall, u_top),
        BoundaryConditionSetup(px, px, wall, wall),
        BoundaryConditionSetup(px, px, Neumann(0.0), correction_top),
        BoundaryConditionSetup(px, px, Neumann(0.0), Neumann(0.0)),
        BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(1.0)),
        (xx=bc_s, yy=bc_s, xy=BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(0.0))),
    )
    models = FSIModels(
        growth_source=SaturatingResourceGrowth(0.4, 0.5),
        growth_tensor=IsotropicGrowthTensor(),
        viscosity=ConstantViscosity(0.05),
        diffusivity=ConstantDiffusivity(0.01),
        resource_consumption=SaturatingResourceConsumption(0.05, 0.5),
        tensor_relaxation=NoRelaxation(),
        elastic_stress=LinearInternalTensorStress(0.5),
        phase_field_method=PirozzoliUWCDIPhaseField(1.0),
    )
    numerics = IMEXNumerics(
        scheme=scheme,
        linear_solvers=LinearSolverOptions(velocity_method=:direct, resource_method=:direct),
        structure_extension=GeometricStructureExtension(20.0, 4.0; safety_cutoff=0.0),
        projection_reltol=1e-13,
    )
    context = build_imex_context(metrics, bcs, models; numerics=numerics, use_projection_amg=false)
    work = allocate_imex_workspace(metrics)
    phi = [((x - 0.5)^2 + y^2 <= 0.3^2) ? 1.0 : 0.0 for x in grid.x_p, y in grid.y_p]
    state = FSIState(zeros(N + 1, N), zeros(N, N + 1), phi, ones(N, N), ones(N, N), ones(N, N), zeros(N, N))
    return metrics, context, work, state
end

@testset "StructurePreservingSSPIMEX2: open outlet" begin
    N = 16
    outlet = StructurePreservingSSPIMEX2(open_outlet=true)

    # Configurations that violate the assumptions of the outlet formulation are
    # refused before the state is modified.
    _, context, work, state = sp_cavity(N; scheme=outlet)
    @test_throws ArgumentError integrate_step!(state, 0.0, 0.01, context, work)
    varying = [0.1 * sin(2pi * (i - 1) / N) for i in 1:(N + 1)]
    for (correction_top, u_top) in (
        (Neumann(0.0), Dirichlet(0.0)),                    # no potential datum
        (Dirichlet(0.1), Dirichlet(0.0)),                  # nonzero potential
        (Dirichlet([k == 3 ? 1e-3 : 0.0 for k in 1:N]), Dirichlet(0.0)),
        (Dirichlet(0.0), Dirichlet(varying)),              # d_x u != 0 on the edge
    )
        _, context, work, state = sp_channel(N; scheme=outlet, correction_top=correction_top, u_top=u_top)
        snapshot = deepcopy(state)
        @test_throws ArgumentError integrate_step!(state, 0.0, 0.01, context, work)
        @test state.U == snapshot.U && state.V == snapshot.V && state.phi == snapshot.phi
    end

    # A constant, nonzero tangential velocity satisfies the assumptions.
    for u_top in (Dirichlet(0.2), Dirichlet(fill(0.2, N + 1)))
        _, context, work, state = sp_channel(N; scheme=outlet, u_top=u_top)
        make_velocity_compatible!(state, context, work)
        report = integrate_step!(state, 0.0, 0.1 / N, context, work)
        @test report.maximum_divergence_residual <= 1e-9
        @test report.non_spd_cells == 0
    end

    # Growing biofilm in the x-periodic channel with an open upper edge.
    metrics, context, work, state = sp_channel(N; scheme=outlet)
    make_velocity_compatible!(state, context, work)
    for n in 1:10
        report = integrate_step!(state, (n - 1) * 0.1 / N, 0.1 / N, context, work)
        @test report.maximum_divergence_residual <= 1e-9
        @test report.minimum_phi >= -10 * eps(Float64)
        @test report.maximum_phi <= 1.0 + 10 * eps(Float64)
        @test report.maximum_abs_sigma_determinant_error <= 1e-12
        @test report.non_spd_cells == 0
        @test abs(report.biomass_balance_defect) <= 1e-12
    end
    # The outflow through the upper edge balances the volumetric growth.
    growth = sum(work.G[i, j] * metrics.dx_c[i] * metrics.dy_c[j] for i in 1:N, j in 1:N)
    outflow = sum(state.V[i, N + 1] * metrics.dx_c[i] for i in 1:N)
    @test outflow > 0.0
    @test abs(outflow - growth) <= 1e-8 * growth

    # The outlet changes the solution relative to the face-velocity treatment.
    _, context_f, work_f, state_f = sp_channel(N; scheme=StructurePreservingSSPIMEX2())
    make_velocity_compatible!(state_f, context_f, work_f)
    for n in 1:10
        integrate_step!(state_f, (n - 1) * 0.1 / N, 0.1 / N, context_f, work_f)
    end
    @test maximum(abs, state_f.V[:, N + 1] .- state.V[:, N + 1]) > 1e-6
end

@testset "StructurePreservingSSPIMEX2: second-order temporal self-convergence with growth and open outlet" begin
    function solve(n; T=0.1)
        _, context, work, state = sp_channel(16; scheme=StructurePreservingSSPIMEX2(open_outlet=true))
        make_velocity_compatible!(state, context, work)
        dt = T / n
        for k in 1:n
            integrate_step!(state, (k - 1) * dt, dt, context, work)
        end
        return state
    end
    solutions = [solve(n) for n in (8, 16, 32, 64)]
    for name in (:U, :V, :phi, :resource, :sigma_xy)
        e = [maximum(abs, getfield(solutions[k], name) .- getfield(solutions[k + 1], name)) for k in 1:3]
        @test all(log2.(e[1:2] ./ e[2:3]) .> 1.85)
    end
end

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

    # Strongly stretched tensors remain SPD with unit determinant.
    sxx, syy, sxy = sigma_from_psi(12.0, -5.0)
    @test sxx * syy - sxy^2 ≈ 1.0 atol=1e-4
    @test sxx > 0.0 && syy > 0.0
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

using Test
using LinearAlgebra
using EulerianFSI
using EulerianFSI.LogStructureTensor
using EulerianFSI.Operators: divergence

# Statements verified here are of two kinds. Exact-arithmetic identities of the
# method are checked with rational arithmetic or to a few rounding errors of
# the quantities involved; floating-point conditioning (the growth of cosh r
# and the rounding of r = |Psi|) enters only through explicitly scaled bounds.

@testset "Log structure tensor: kinematic functions without cancellation" begin
    LT = EulerianFSI.LogStructureTensor
    setprecision(BigFloat, 256) do
        g_ref(r) = r == 0 ? big(-1) / 3 : (1 - big(r) * coth(big(r))) / big(r)^2
        h_ref(r) = r == 0 ? big(1) : big(r) * coth(big(r))
        s_ref(r) = r == 0 ? big(1) : sinh(big(r)) / big(r)
        radii = vcat(0.0, 10.0 .^ range(-12, log10(30.0); length=600),
                     [1e-4, 1e-3, 2.0, prevfloat(3.0), 3.0, nextfloat(3.0)])
        for (f, ref) in ((LT._rcoth_defect, g_ref), (LT._rcoth, h_ref), (LT._sinhc, s_ref))
            worst = maximum(r -> Float64(abs(f(r) - ref(r)) / abs(ref(r))), radii)
            @test worst <= 4 * eps(Float64)
        end
    end
    # Removable limits H(0) = 1 and g(0) = -1/3.
    @test LT._rcoth(0.0) == 1.0
    @test LT._rcoth_defect(0.0) == -1.0 / 3.0
    @test LT._sinhc(0.0) == 1.0
end

@testset "Log structure tensor: elastic strain exp(Psi) - I" begin
    setprecision(BigFloat, 256) do
        for r in vcat(0.0, 10.0 .^ range(-12, log10(30.0); length=200)), theta in (0.3, 1.9, 3.7, 5.1)
            p, q = r * cos(theta), r * sin(theta)
            e = elastic_strain_from_psi(p, q)
            P, Q = big(p), big(q)
            R = sqrt(P^2 + Q^2)
            s = R == 0 ? big(1) : sinh(R) / R
            exact = ((cosh(R) - 1) + s * P, (cosh(R) - 1) - s * P, s * Q)
            # Componentwise error relative to the size cosh(r) - 1 + sinh(r) of
            # the entries; the factor 1 + r accounts for the rounding of r.
            scale = R == 0 ? big(1) : (cosh(R) - 1) + s * R
            @test all(Float64(abs(e[k] - exact[k]) / scale) <= 8 * (1 + r) * eps(Float64) for k in 1:3)
        end
    end
    # Consistency with the exponential away from the small-r regime.
    for (p, q) in ((0.3, -0.2), (1.7, 0.4), (-4.0, 2.5))
        sxx, syy, sxy = sigma_from_psi(p, q)
        exx, eyy, exy = elastic_strain_from_psi(p, q)
        @test exx ≈ sxx - 1.0 rtol=1e-13
        @test eyy ≈ syy - 1.0 rtol=1e-13
        @test exy ≈ sxy rtol=1e-13
    end
    # Relative accuracy as r -> 0, where sigma - I loses all digits.
    exx, eyy, exy = elastic_strain_from_psi(1e-10, -2e-10)
    @test exx ≈ 1e-10 rtol=1e-9
    @test eyy ≈ -1e-10 rtol=1e-9
    @test exy ≈ -2e-10 rtol=1e-9
    @test elastic_strain_from_psi(0.0, 0.0) == (0.0, 0.0, 0.0)
    p = [0.1 -0.4; 2.0 0.0]
    q = [0.0 0.3; -1.0 1e-9]
    exx, eyy, exy = similar(p), similar(p), similar(p)
    elastic_strain_from_psi!(exx, eyy, exy, p, q)
    @test all((exx[k], eyy[k], exy[k]) == elastic_strain_from_psi(p[k], q[k]) for k in eachindex(p))
end

function _channel_metrics(N)
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    return grid, build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
end

@testset "UWCDI: inflow donor on an open boundary" begin
    PF = EulerianFSI.PhaseFieldMethods
    N = 8
    grid, metrics = _channel_metrics(N)
    seed = Ref(2024)
    rnd() = (seed[] = (1103515245 * seed[] + 12345) % 2^31; seed[] / 2^31 - 0.5)
    U = [rnd() for i in 1:(N + 1), j in 1:N]
    U[end, :] .= U[1, :]
    V = [rnd() for i in 1:N, j in 1:(N + 1)]
    V[:, 1] .= 0.0
    V[:, N + 1] .= [isodd(i) ? -0.4 : 0.3 for i in 1:N]
    phi = [0.5 * (1 + tanh((0.3 - hypot(x - 0.5, y - 0.6)) / 0.1)) for x in grid.x_p, y in grid.y_p]
    px = Periodic()
    phi_in = [0.1 * i for i in 1:N]
    open_bc = BoundaryConditionSetup(px, px, Neumann(0.0), AdvectiveOutflow(phi_in))
    closed_bc = BoundaryConditionSetup(px, px, Neumann(0.0), Neumann(0.0))
    for alpha in (1.0, Float64(N))
        model = PirozzoliUWCDIPhaseField(alpha)
        fx, fy = PF._uwcdi_fluxes(model, U, V, phi, metrics, open_bc)
        fx0, fy0 = PF._uwcdi_fluxes(model, U, V, phi, metrics, closed_bc)
        # Face differences vanish on Neumann and open sides alike, so the
        # normals and every flux except the inflow faces of the open side agree.
        _, ny = PF._normal_components_on_faces(phi, metrics, open_bc, model.delta_normal)
        @test fx == fx0
        @test fy[:, 1:N] == fy0[:, 1:N]
        for i in 1:N
            v = V[i, N + 1]
            if v < 0.0
                b = phi_in[i]
                @test fy[i, N + 1] == b * (v + abs(v) / alpha * ny[i, N + 1] * (1.0 - b))
            else
                @test fy[i, N + 1] == fy0[i, N + 1]
            end
        end
        # Scalar, vector and callable data describe the same donor.
        for data in (fill(0.37, N), 0.37, i -> 0.37)
            bc = BoundaryConditionSetup(px, px, Neumann(0.0), AdvectiveOutflow(data))
            @test PF._uwcdi_fluxes(model, U, V, phi, metrics, bc) ==
                  PF._uwcdi_fluxes(model, U, V, phi, metrics,
                                   BoundaryConditionSetup(px, px, Neumann(0.0), AdvectiveOutflow(0.37)))
        end
    end
end

@testset "UWCDI: Euler bounds with open-boundary inflow" begin
    # One forward-Euler value phi + dt R stays in [0, 1] for non-solenoidal
    # face velocities, inflow and outflow through the open side and inflow data
    # in [0, 1], at Courant number one (realized-divergence source).
    N = 10
    grid, metrics = _channel_metrics(N)
    seed = Ref(77)
    rnd() = (seed[] = (1103515245 * seed[] + 12345) % 2^31; seed[] / 2^31 - 0.5)
    px = Periodic()
    for trial in 1:6, alpha in (1.0, Float64(N)), phi_in in (0.0, 0.37, 1.0)
        U = [2 * rnd() for i in 1:(N + 1), j in 1:N]
        U[end, :] .= U[1, :]
        V = [2 * rnd() for i in 1:N, j in 1:(N + 1)]
        V[:, 1] .= 0.0
        phi = trial <= 3 ?
            [((x - 0.5)^2 + (y - 0.7)^2 <= 0.25^2) ? 1.0 : 0.0 for x in grid.x_p, y in grid.y_p] :
            [clamp(0.5 + rnd(), 0.0, 1.0) for x in grid.x_p, y in grid.y_p]
        bc = BoundaryConditionSetup(px, px, Neumann(0.0), AdvectiveOutflow(phi_in))
        dt = 1.0 / transport_cfl_number(U, V, 1.0, metrics)
        R = phase_field_rhs(PirozzoliUWCDIPhaseField(alpha), U, V, phi, divergence(U, V, metrics), metrics, bc)
        euler = phi .+ dt .* R
        @test minimum(euler) >= -8 * eps(Float64)
        @test maximum(euler) <= 1.0 + 8 * eps(Float64)
    end
end

@testset "UWCDI: doubly regularized face normal" begin
    # For an affine indicator the centred cell gradient is exact in cells
    # whose neighbours lie in the domain, and the face normal between two such
    # cells is T_delta(T_delta(z)) = z / sqrt((1 + delta^2)|z|^2 + delta^4).
    PF = EulerianFSI.PhaseFieldMethods
    N = 8
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=false, periodic_y=false)
    bc = BoundaryConditionSetup(Neumann(0.0), Neumann(0.0), Neumann(0.0), Neumann(0.0))
    b, c, delta = 0.2, -0.5, 0.3
    phi = [0.4 + b * x + c * y for x in grid.x_p, y in grid.y_p]
    nx, ny = PF._normal_components_on_faces(phi, metrics, bc, delta)
    scale = sqrt((1 + delta^2) * (b^2 + c^2) + delta^4)
    @test all(nx[i, j] ≈ b / scale for i in 3:(N - 1), j in 2:(N - 1))
    @test all(ny[i, j] ≈ c / scale for i in 2:(N - 1), j in 3:(N - 1))
end

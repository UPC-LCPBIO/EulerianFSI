using Test
using LinearAlgebra
using EulerianFSI
using EulerianFSI.LogStructureTensor
using EulerianFSI.Operators: divergence, velocity_gradient
using EulerianFSI.TransportConstitutive: resource_sink!
using EulerianFSI.GrowthModels: growth_source!
using EulerianFSI.OpenChannelOperators
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.ResourceTransport: assemble_resource_mass_operator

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

@testset "UWCDI: alpha = N is the consistent compression alpha_h = 1/h" begin
    # On the unit square, PirozzoliUWCDIPhaseField(N) gives every interior face
    # the flux F = u b + |u| beta b (1 - b) with donor b and
    # beta = (n_f . n_Kf) / alpha_h = h (n_f . n_Kf).
    PF = EulerianFSI.PhaseFieldMethods
    N = 8
    grid, metrics = _channel_metrics(N)
    h = 1 / N
    @test all(metrics.dx_c .== h) && all(metrics.dy_c .== h)
    model = PirozzoliUWCDIPhaseField(N)
    U = [0.7 * sin(2pi * (i - 1) / N + 0.3) * cos(pi * grid.y_p[j]) for i in 1:(N + 1), j in 1:N]
    U[end, :] .= U[1, :]
    V = [j == 1 ? 0.0 : 0.6 * cos(2pi * grid.x_p[i]) * sin(pi * (j - 1) / N) for i in 1:N, j in 1:(N + 1)]
    phi = [0.5 * (1 + tanh((0.3 - hypot(x - 0.5, y - 0.5)) / 0.1)) for x in grid.x_p, y in grid.y_p]
    px = Periodic()
    bc = BoundaryConditionSetup(px, px, Neumann(0.0), AdvectiveOutflow(0.0))
    fx, fy = PF._uwcdi_fluxes(model, U, V, phi, metrics, bc)
    nx, ny = PF._normal_components_on_faces(phi, metrics, bc, model.delta_normal)
    flux(u, b, n) = u * b + abs(u) * (h * n) * b * (1 - b)
    for j in 1:N, i in 2:N
        b = U[i, j] >= 0 ? phi[i - 1, j] : phi[i, j]
        @test fx[i, j] ≈ flux(U[i, j], b, nx[i, j]) atol=4eps()
    end
    for j in 2:N, i in 1:N
        b = V[i, j] >= 0 ? phi[i, j - 1] : phi[i, j]
        @test fy[i, j] ≈ flux(V[i, j], b, ny[i, j]) atol=4eps()
    end
    @test maximum(abs, nx) > 0.5 && maximum(abs, ny) > 0.5   # compression is active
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

@testset "Growth derivatives and frozen consumption coefficient" begin
    GM = EulerianFSI.GrowthModels
    TC = EulerianFSI.TransportConstitutive
    # Exact rational identities for G = phi g c/(K + c): G is linear in phi,
    # and the difference quotient in c satisfies
    # [G(c + k) - G(c)]/k * (K + c + k)/(K + c) = G_c exactly.
    model = SaturatingResourceGrowth(big(7) // 5, big(1) // 3)
    phi = [big(0) // 1, big(1) // 4, big(1) // 1, big(5) // 7]
    c = [big(0) // 1, big(2) // 9, big(3) // 1, big(1) // 11]
    G = similar(phi)
    Gphi = similar(phi)
    Gc = similar(phi)
    growth_source!(G, model, phi, c)
    GM.growth_source_derivatives!(Gphi, Gc, model, phi, c)
    @test Gphi .* phi == G
    k = big(1) // 13
    Gk = similar(phi)
    growth_source!(Gk, model, phi, c .+ k)
    K = model.half_saturation
    @test (Gk .- G) ./ k .* (K .+ c .+ k) ./ (K .+ c) == Gc
    @test Gphi == model.rate .* c ./ (K .+ c)
    @test Gc == model.rate .* phi .* K ./ (K .+ c) .^ 2

    GM.growth_source_derivatives!(Gphi, Gc, NoGrowth(), phi, c)
    @test all(iszero, Gphi) && all(iszero, Gc)
    @test_throws DimensionMismatch GM.growth_source_derivatives!(zeros(3), zeros(4), model, zeros(4), zeros(4))

    # d(phi, c) = c_max phi/(K_C + c) is the frozen coefficient of the sink
    # c_max phi c/(K_C + c), finite and non-negative for phi, c >= 0.
    _, metrics = _channel_metrics(4)
    phi_f = [0.0 0.2 1.0 0.5; 0.3 0.0 0.9 1.0; 0.1 0.6 0.0 0.4; 1.0 1.0 0.25 0.75]
    c_f = [0.0 1.0 2.5 0.1; 0.0 3.0 0.0 1e-12; 5.0 0.2 0.7 0.0; 0.3 0.0 1.0 4.0]
    consumption = SaturatingResourceConsumption(0.8, 0.25)
    d = zeros(4, 4)
    sink = zeros(4, 4)
    TC.consumption_coefficient!(d, consumption, phi_f, c_f, metrics)
    resource_sink!(sink, consumption, phi_f, c_f, metrics)
    @test all(d .>= 0.0) && all(isfinite, d)
    @test d ≈ 0.8 .* phi_f ./ (0.25 .+ c_f) rtol=2 * eps(Float64)
    @test d .* c_f ≈ sink rtol=4 * eps(Float64)
    TC.consumption_coefficient!(d, NoResourceConsumption(), phi_f, c_f, metrics)
    @test all(iszero, d)
    @test_throws ArgumentError TC.consumption_coefficient!(d, consumption, fill(NaN, 4, 4), c_f, metrics)
end

# ------------------------------------------------------------------------------
# Open-channel operators
# ------------------------------------------------------------------------------

const _OC = EulerianFSI.OpenChannelOperators
const _QQ = Rational{BigInt}

function _uniform_rational_geometry(n)
    h = big(1) // n
    return _OC.OpenChannelGeometry(n, n, fill(h, n), fill(h, n), fill(h, n + 1), fill(h, n + 1)), h
end

"""
Reference rows of the channel operators on the uniform N x N channel, written
out independently of their assembly.
"""
function _reference_channel_rows(n)
    h = big(1) // n
    m = n * n
    unit(k, len) = (v = zeros(_QQ, len); v[k] = 1; v)
    cell(i, j) = mod1(i, n) + (j - 1) * n
    Ur(i, j) = unit(cell(i, j), 2m)
    Vr(i, j) = j == 0 ? zeros(_QQ, 2m) : unit(m + cell(i, j), 2m)
    # Viscosity fixture of the accepted verification script (0-based index).
    nu(i, j) = 1 + (1 + (cell(i, j) - 1)^2) // 7
    function nuq(i, j)
        js = [t for t in (j, j + 1) if 1 <= t <= n]
        return sum(nu(a, t) for t in js for a in (i, i - 1)) / (2 * length(js))
    end
    X(i, j) = (Ur(i + 1, j) - Ur(i, j)) / h
    Y(i, j) = (Vr(i, j) - Vr(i, j - 1)) / h
    function S(i, j)
        a = j == 0 ? 2 * Ur(i, 1) : j == n ? -2 * Ur(i, n) : Ur(i, j + 1) - Ur(i, j)
        return (a + Vr(i, j) - Vr(i - 1, j)) / h
    end
    D = zeros(_QQ, m, 2m)
    Hm = zeros(_QQ, 2m, m)
    L = zeros(_QQ, 2m, 2m)
    gram = zeros(_QQ, 2m, 2m)
    for j in 1:n, i in 1:n
        c = cell(i, j)
        D[c, :] = X(i, j) + Y(i, j)
        Hm[c, :] = (unit(c, m) - unit(cell(i - 1, j), m)) / h
        Hm[m + c, :] = j < n ? (unit(cell(i, j + 1), m) - unit(c, m)) / h : -2 * unit(c, m) / h
        x, y = X(i, j), Y(i, j)
        gram .+= 2 * h^2 * nu(i, j) .* (x * x' .+ y * y')
        u = 2 * (nu(i, j) * x - nu(i - 1, j) * X(i - 1, j)) / h
        u += j < n ? nuq(i, j) * S(i, j) / h : nuq(i, n) * (-2 * Ur(i, n) + Vr(i, n) - Vr(i - 1, n)) / h^2
        u -= j > 1 ? nuq(i, j - 1) * S(i, j - 1) / h : 2 * nuq(i, 0) * Ur(i, 1) / h^2
        L[c, :] = u
        if j < n
            v = (nuq(i + 1, j) * S(i + 1, j) - nuq(i, j) * S(i, j)) / h
            v += 2 * (nu(i, j + 1) * Y(i, j + 1) - nu(i, j) * y) / h
        else
            v = 4 * nu(i, n) * (Vr(i, n - 1) - Vr(i, n)) / h^2
            v += (nuq(i + 1, n) * (Vr(i + 1, n) - Vr(i, n) - 2 * Ur(i + 1, n)) +
                  nuq(i, n) * (Vr(i - 1, n) - Vr(i, n) + 2 * Ur(i, n))) / h^2
        end
        L[m + c, :] = v
    end
    for j in 0:n, i in 1:n
        s = S(i, j)
        gram .+= h^2 * nuq(i, j) .* (s * s') ./ (j in (0, n) ? 2 : 1)
    end
    nu_cells = [nu(i, j) for i in 1:n, j in 1:n]
    return (; D, H=Hm, L, gram, nu_cells, S, h)
end

@testset "Open-channel operators: exact adjointness, lift and variable-viscosity work" begin
    for n in (3, 4, 5)
        geometry, h = _uniform_rational_geometry(n)
        ops = build_open_channel_operators(geometry)
        ref = _reference_channel_rows(n)
        m = n * n
        D = Matrix(ops.D)
        Hm = Matrix(ops.H)
        M = Diagonal(ops.velocity_mass)
        W = Diagonal(ops.cell_volume)
        # Divergence, gradient and masses are those of the reference rows.
        @test D == ref.D
        @test Hm == ref.H
        @test ops.velocity_mass == vcat(fill(h^2, 2m - n), fill(h^2 / 2, n))
        @test ops.cell_volume == fill(h^2, m)
        # Adjointness M H = -D' W and the explicit lift U = 0,
        # V_ij = h sum_{l <= j} g_il, which gives D full row rank.
        @test M * Hm == -transpose(D) * W
        lift = zeros(_QQ, 2m, m)
        for j in 1:n, i in 1:n, t in 1:j
            lift[m + i + (j - 1) * n, i + (t - 1) * n] = h
        end
        @test D * lift == Matrix{_QQ}(I, m, m)
        # D H is invertible; the lift B_D = H (D H)^{-1} and the projection
        # P = I - B_D D satisfy D B_D = I, P H = 0, D P = 0 and P^2 = P.
        DH = D * Hm
        @test det(DH) != 0
        B = Hm * inv(DH)
        P = Matrix{_QQ}(I, 2m, 2m) - B * D
        @test D * B == Matrix{_QQ}(I, m, m)
        @test iszero(P * Hm) && iszero(D * P) && P * P == P
        # The viscous operator equals the reference rows for a variable
        # viscosity and satisfies the work identity -M L = Gram form.
        L = Matrix(build_open_channel_viscous_operator(ops, ref.nu_cells))
        @test L == ref.L
        @test -M * L == ref.gram
        @test -M * L == transpose(-M * L)
        # Shear rates and corner weights.
        for j in 0:n, i in 1:n
            k = i + j * n
            @test Vector(ops.S[k, :]) == ref.S(i, j)
            @test ops.corner_weight[k] == (j in (0, n) ? h^2 / 2 : h^2)
        end
    end
end

@testset "Open-channel operators: floating point, layout and existing viscous assembly" begin
    N = 6
    grid, metrics = _channel_metrics(N)
    ops = build_open_channel_operators(metrics)
    exact = build_open_channel_operators(_uniform_rational_geometry(N)[1])
    for name in (:D, :H, :X, :Y, :S)
        @test Matrix(getfield(ops, name)) ≈ Float64.(Matrix(getfield(exact, name))) rtol=4 * eps(Float64)
    end
    @test ops.velocity_mass ≈ Float64.(exact.velocity_mass) rtol=4 * eps(Float64)
    @test ops.cell_volume ≈ Float64.(exact.cell_volume) rtol=4 * eps(Float64)

    # Gather and scatter of the unknowns.
    seed = Ref(31)
    rnd() = (seed[] = (1103515245 * seed[] + 12345) % 2^31; seed[] / 2^31 - 0.5)
    U = [rnd() for i in 1:(N + 1), j in 1:N]
    U[end, :] .= U[1, :]
    V = [rnd() for i in 1:N, j in 1:(N + 1)]
    V[:, 1] .= 0.0
    u = open_channel_velocity_vector(ops, U, V)
    U2, V2 = fill(NaN, N + 1, N), fill(NaN, N, N + 1)
    open_channel_velocity_arrays!(U2, V2, ops, u)
    @test U2 == U && V2 == V
    @test reshape(ops.D * u, N, N) ≈ divergence(U, V, metrics) rtol=1e-13

    # L coincides with the compact symmetric-gradient assembly of the existing
    # operators plus the homogeneous outlet blocks of the open-outlet option
    # of StructurePreservingSSPIMEX2 (outlet velocities relabelled as
    # unknowns, affine parts removed).
    phi = [0.5 * (1 + tanh((0.3 - hypot(x - 0.5, y)) / 0.1)) for x in grid.x_p, y in grid.y_p]
    nu = zeros(N, N)
    EulerianFSI.TransportConstitutive.viscosity_field!(nu, HarmonicPhaseViscosity(0.02, 0.5), phi, metrics)
    L = build_open_channel_viscous_operator(ops, nu)
    px = Periodic()
    wall = Dirichlet(0.0)
    bc_s = BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(1.0))
    old_bcs = FSIBoundaryConditions(
        BoundaryConditionSetup(px, px, wall, wall),
        BoundaryConditionSetup(px, px, wall, wall),
        BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(0.0)),
        BoundaryConditionSetup(px, px, Neumann(0.0), Neumann(0.0)),
        BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(1.0)),
        (xx=bc_s, yy=bc_s, xy=BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(0.0))),
    )
    old_models = FSIModels(
        viscosity=HarmonicPhaseViscosity(0.02, 0.5),
        tensor_relaxation=NoRelaxation(),
        elastic_stress=LinearInternalTensorStress(0.5),
        phase_field_method=PirozzoliUWCDIPhaseField(1.0),
    )
    old_context = build_imex_context(metrics, old_bcs, old_models;
        numerics=IMEXNumerics(scheme=StructurePreservingSSPIMEX2(open_outlet=true),
                              linear_solvers=LinearSolverOptions(velocity_method=:direct)),
        use_projection_amg=false)
    old_work = allocate_imex_workspace(metrics)
    old_work.viscosity .= nu
    outlet = EulerianFSI.TimeIntegrationIMEX._outlet_operators(old_work, old_context)
    OPS = EulerianFSI.Operators
    gradients = OPS.build_velocity_gradient_operators(metrics, old_bcs.U, old_bcs.V)
    compact = OPS.build_viscous_operator(metrics, nu, gradients, old_bcs.U, old_bcs.V)
    @test all(iszero, compact.boundary)
    x = vcat(vec(U[1:N, :]), vec(V[:, 1:N]))
    v_gamma = V[:, N + 1]
    interior = compact.matrix * x .+ outlet.B * v_gamma
    outlet_rows = outlet.C * x .+ outlet.L * v_gamma
    Lu = L * u
    scale = maximum(abs, Lu)
    nc = N * N
    @test maximum(abs, Lu[1:nc] .- interior[1:nc]) <= 1e-12 * scale
    for j in 2:N, i in 1:N
        @test abs(Lu[nc + i + (j - 2) * N] - interior[nc + i + (j - 1) * N]) <= 1e-12 * scale
    end
    @test maximum(abs, Lu[(2nc - N + 1):2nc] .- outlet_rows) <= 1e-12 * scale
end

@testset "Open-channel operators: unique solvability of the saddle systems" begin
    # Exact: the saddle matrix is nonsingular for every b >= 0 (no condition
    # on b nu/h^2), including the projection b = 0.
    geometry, h = _uniform_rational_geometry(3)
    ops = build_open_channel_operators(geometry)
    nu = [big(1) // 50 * (1 + i + 2j) for i in 1:3, j in 1:3]
    L = build_open_channel_viscous_operator(ops, nu)
    for b in (big(0) // 1, big(1) // 1000, big(10)^6 // 1)
        @test det(Matrix(build_open_channel_saddle_matrix(ops, L, b, big(1) // 100))) != 0
    end
    # Floating point: residuals of a direct solve for b nu/h^2 up to 1e6.
    N = 8
    _, metrics = _channel_metrics(N)
    ops = build_open_channel_operators(metrics)
    seed = Ref(5)
    rnd() = (seed[] = (1103515245 * seed[] + 12345) % 2^31; seed[] / 2^31 - 0.5)
    nu = [0.01 + 0.5 * (rnd() + 0.5) for i in 1:N, j in 1:N]
    L = build_open_channel_viscous_operator(ops, nu)
    r = [rnd() for _ in 1:(2N * N)]
    g = [rnd() for _ in 1:(N * N)]
    for (b, gamma) in ((0.0, 1.0), (1e-3, 1e-3), (1e-3 / 2, 1e-3), (1e6 / (0.5 * N^2), 1.0))
        K = build_open_channel_saddle_matrix(ops, L, b, gamma)
        x = lu(K) \ vcat(r, g)
        u, p = x[1:(2N * N)], x[(2N * N + 1):end]
        @test maximum(abs, ops.D * u .- g) <= 1e-10 * max(1.0, maximum(abs, g))
        @test maximum(abs, u .- b .* (L * u) .+ gamma .* (ops.H * p) .- r) <=
              1e-9 * max(1.0, b * maximum(abs, L * u))
        @test all(iszero, lu(K) \ zeros(size(K, 1)))
    end
    @test_throws ArgumentError build_open_channel_saddle_matrix(ops, L, -1.0, 1.0)
    @test_throws ArgumentError build_open_channel_saddle_matrix(ops, L, 1.0, 0.0)
    @test_throws ArgumentError build_open_channel_viscous_operator(ops, zeros(N, N))
end

@testset "Open-channel operators: outlet traction load" begin
    n = 4
    geometry, h = _uniform_rational_geometry(n)
    ops = build_open_channel_operators(geometry)
    nu = [1 + big(i + 3j) // 11 for i in 1:n, j in 1:n]
    G = [big(2i - j) // 5 for i in 1:n, j in 1:n]
    p_gamma = [big(i) // 3 - 1 for i in 1:n]
    EX(z) = top_boundary_extrapolation(ops, z)
    @test EX(G) == [(3G[i, n] - G[i, n - 1]) / 2 for i in 1:n]
    load = open_channel_outlet_traction_load(ops, nu, G, p_gamma)
    @test load == (4 .* EX(nu .* G) .- 2 .* p_gamma) ./ h
    # Exact trace increment against the frozen-viscosity variant 2 nu_N EX(G).
    @test 4 .* (EX(nu .* G) .- nu[:, n] .* EX(G)) == 2 .* (nu[:, n] .- nu[:, n - 1]) .* G[:, n - 1]

    # Boundary Taylor terms: with u = 0 on Gamma, d_y v = G there and the
    # normal viscous difference (2 EX(nu G) - 2 nu_N Y_N)/(h/2) of the outlet
    # half cell approximates d_y(2 nu d_y v) = 12 at y = 1 with an O(h) error
    # for nu = 1 + y^2, G = 1 + y; the frozen-viscosity variant leaves the
    # residual -2 nu' G = -8.
    residuals = _QQ[]
    variants = _QQ[]
    for n in (8, 16, 32, 64)
        geometry, h = _uniform_rational_geometry(n)
        column = build_open_channel_operators(
            _OC.OpenChannelGeometry(1, n, [h], fill(h, n), fill(h, 2), fill(h, n + 1))
        )
        yc = [(j - big(1) // 2) * h for j in 1:n]
        nu_c = reshape(1 .+ yc .^ 2, 1, n)
        G_c = reshape(1 .+ yc, 1, n)
        YN = 2 - h / 2                             # cell average of G over the top cell
        load = top_boundary_extrapolation(column, nu_c .* G_c)[1]
        push!(residuals, (2 * load - 2 * nu_c[n] * YN) / (h / 2) - 12)
        push!(variants, (2 * nu_c[n] * top_boundary_extrapolation(column, G_c)[1] - 2 * nu_c[n] * YN) / (h / 2) - 12)
    end
    @test all(1.9 .< residuals[1:3] ./ residuals[2:4] .< 2.1)
    @test abs(Float64(variants[end]) + 8) < 0.1
end

# ------------------------------------------------------------------------------
# Resource mass operator
# ------------------------------------------------------------------------------

const _RT = EulerianFSI.ResourceTransport

function _rational_resource_fixture(n)
    geometry, h = _uniform_rational_geometry(n)
    U = [big(3i - 2j + 1) // 7 - big(1) // 3 for i in 1:(n + 1), j in 1:n]
    U[n + 1, :] .= U[1, :]
    V = [j == 1 ? big(0) // 1 : big(i * j - 4) // 5 for i in 1:n, j in 1:(n + 1)]
    V[:, n + 1] .= [isodd(i) ? -big(2) // 3 : big(1) // 2 for i in 1:n]
    D = [big(1) // (10 + i + 2j) for i in 1:n, j in 1:n]
    d = [big(max(i + j - 3, 0)) // 9 for i in 1:n, j in 1:n]
    return geometry, h, U, V, D, d
end

@testset "Resource mass operator: structure, balance and positive factors" begin
    n = 3
    geometry, h, U, V, D, d = _rational_resource_fixture(n)
    c_in = [big(i) // 4 for i in 1:n]
    c_D = [big(1) // 2 + big(i) // 7 for i in 1:n]
    W = h^2
    for (bottom, top) in ((nothing, nothing), (c_D, nothing), (nothing, 2 .* c_D), (c_D, 2 .* c_D))
        A, s = assemble_resource_mass_operator(geometry, U, V, D, d;
                                               inflow_top=c_in, bottom_dirichlet=bottom, top_dirichlet=top)
        A = Matrix(A)
        # Non-negative off-diagonal entries, non-positive column sums, s >= 0.
        @test all(A[k, l] >= 0 for k in 1:(n * n), l in 1:(n * n) if k != l)
        @test all(sum(A; dims=1) .<= 0)
        @test all(s .>= 0)
        # Discrete balance: the cell sum of A m + s for m = W y is the
        # consumption plus the outward boundary fluxes of y.
        y = [big(2 + i - j) // 3 for i in 1:n, j in 1:n]
        boundary = big(0) // 1
        for i in 1:n
            Q = h * V[i, n + 1]
            Tt = top === nothing ? 0 : h * D[i, n] / (h / 2)
            boundary += max(Q, 0) * y[i, n] + min(Q, 0) * c_in[i] + (top === nothing ? 0 : Tt * (y[i, n] - top[i]))
            bottom === nothing || (boundary += h * D[i, 1] / (h / 2) * (y[i, 1] - bottom[i]))
        end
        @test sum(A * vec(W .* y) .+ s) == -sum(W .* d .* y) - boundary
        # Exact non-negativity of (I - b A)^{-1} for every b > 0, and of
        # I + b A exactly when b max(-A_KK) <= 1.
        lambda = maximum(-A[k, k] for k in 1:(n * n))
        Id = Matrix{_QQ}(I, n * n, n * n)
        for b in (big(1) // 10, big(1) // 1, big(100) // 1)
            @test all(inv(Id - b .* A) .>= 0)
        end
        @test all(Id + A ./ lambda .>= 0)
        @test any(Id + 2 .* A ./ lambda .< 0)
    end
    # Interior face: harmonic conductance and upwind advection.
    A, _ = assemble_resource_mass_operator(geometry, U, V, D, d; inflow_top=c_in)
    harmonic(a, b) = 2a * b / (a + b)
    K, K2 = 1, 1 + n                       # cells (1, 1) and (1, 2), y-face V[1, 2]
    Q = h * V[1, 2]
    Tf = h * harmonic(D[1, 1], D[1, 2]) / h
    @test A[K2, K] == (max(Q, 0) + Tf) / W
    @test A[K, K2] == (Tf - min(Q, 0)) / W
end

@testset "Resource mass operator: loaded Dirichlet rows and diffusivity scaling" begin
    # For constant D, zero velocity and c = 1 + y^2 with exact Dirichlet data,
    # the rows next to Gamma_0 and Gamma equal (3/2) D against d_yy(D c) = 2D;
    # interior rows are exact. This pointwise defect of the boundary rows is a
    # property of the specified operator.
    n = 5
    geometry, h = _uniform_rational_geometry(n)
    Dc = big(3) // 7
    U = zeros(_QQ, n + 1, n)
    V = zeros(_QQ, n, n + 1)
    A, s = assemble_resource_mass_operator(geometry, U, V, fill(Dc, n, n), zeros(_QQ, n, n);
                                           inflow_top=zeros(_QQ, n),
                                           bottom_dirichlet=fill(big(1) // 1, n),
                                           top_dirichlet=fill(big(2) // 1, n))
    c = [1 + ((j - big(1) // 2) * h)^2 for i in 1:n, j in 1:n]
    rows = reshape((A * vec(h^2 .* c) .+ s) ./ h^2, n, n)
    @test all(rows[:, 1] .== 3Dc / 2) && all(rows[:, n] .== 3Dc / 2)
    @test all(rows[:, 2:(n - 1)] .== 2Dc)

    # The diffusive part is linear in the diffusivity and the advective part is
    # independent of it, so a coefficient such as 1/Pe enters once, through D.
    n = 3
    geometry, h, U, V, D, d = _rational_resource_fixture(n)
    c_in = [big(i) // 4 for i in 1:n]
    op(Dfield) = assemble_resource_mass_operator(geometry, U, V, Dfield, d; inflow_top=c_in,
                                                 bottom_dirichlet=fill(big(1) // 2, n),
                                                 top_dirichlet=fill(big(1) // 3, n))
    (A1, s1), (A2, s2), (A4, s4) = op(D), op(D ./ 2), op(D ./ 4)
    @test A1 - A2 == 2 * (A2 - A4)
    @test s1 - s2 == 2 * (s2 - s4)

    # Floating point: harmonic face mean of HarmonicPhaseDiffusivity(1/Pe, L/Pe)
    # equals D_r at the mean indicator divided by Pe, and doubling Pe halves
    # every conductance.
    N = 6
    grid, metrics = _channel_metrics(N)
    phi = [0.5 * (1 + tanh((0.3 - hypot(x - 0.5, y)) / 0.1)) for x in grid.x_p, y in grid.y_p]
    Pe, Lambda = 40.0, 0.2
    Dfield = zeros(N, N)
    EulerianFSI.TransportConstitutive.diffusivity_field!(Dfield, HarmonicPhaseDiffusivity(1 / Pe, Lambda / Pe), phi, metrics)
    Dr(p) = 1 / ((1 - p) + p / Lambda)
    for j in 1:(N - 1), i in 1:N
        @test 2 * Dfield[i, j] * Dfield[i, j + 1] / (Dfield[i, j] + Dfield[i, j + 1]) ≈
              Dr((phi[i, j] + phi[i, j + 1]) / 2) / Pe rtol=1e-13
    end
    Z = zeros(N + 1, N); Zv = zeros(N, N + 1)
    A_pe, _ = assemble_resource_mass_operator(metrics, Z, Zv, Dfield, zeros(N, N); inflow_top=zeros(N))
    A_2pe, _ = assemble_resource_mass_operator(metrics, Z, Zv, Dfield ./ 2, zeros(N, N); inflow_top=zeros(N))
    @test A_2pe ≈ A_pe ./ 2 rtol=1e-14
    h = 1 / N
    K, K2 = 1, 1 + N
    @test A_pe[K2, K] ≈ h * 2 * Dfield[1, 1] * Dfield[1, 2] / (Dfield[1, 1] + Dfield[1, 2]) / h / h^2 rtol=1e-13

    @test_throws ArgumentError assemble_resource_mass_operator(metrics, Z, Zv, zeros(N, N), zeros(N, N); inflow_top=zeros(N))
    @test_throws ArgumentError assemble_resource_mass_operator(metrics, Z, Zv, Dfield, fill(NaN, N, N); inflow_top=zeros(N))
    # The positivity argument assumes a non-negative consumption coefficient:
    # negative values are refused unless they lie within the rounding
    # allowance supplied by the caller, and accepted values are not modified.
    tiny = fill(-1e-17, N, N)
    @test_throws ArgumentError assemble_resource_mass_operator(metrics, Z, Zv, Dfield, tiny; inflow_top=zeros(N))
    A_tiny, _ = assemble_resource_mass_operator(metrics, Z, Zv, Dfield, tiny; inflow_top=zeros(N), consumption_atol=1e-16)
    @test Matrix(A_tiny) == Matrix(A_pe) + 1e-17 * I
    @test_throws ArgumentError assemble_resource_mass_operator(metrics, Z, Zv, Dfield, fill(-1e-3, N, N);
                                                               inflow_top=zeros(N), consumption_atol=1e-16)
    @test_throws ArgumentError assemble_resource_mass_operator(metrics, Z, Zv, Dfield, zeros(N, N);
                                                               inflow_top=zeros(N), consumption_atol=-1.0)
    Vwall = copy(Zv); Vwall[1, 1] = 1.0
    @test_throws ArgumentError assemble_resource_mass_operator(metrics, Z, Vwall, Dfield, zeros(N, N); inflow_top=zeros(N))
end

# ------------------------------------------------------------------------------
# Scheme-owned open-channel boundary data
# ------------------------------------------------------------------------------

const _TI = EulerianFSI.TimeIntegrationIMEX

# Samples of the open-channel data at time t, through the evaluation of the
# scheme: the open channel as a partially open domain with one opening over
# the whole side y = Ly.
function _channel_samples(boundary, metrics, t)
    ops = build_classified_operators(ClassifiedMACGeometry(metrics; bottom=:wall, top=:pressure))
    samples = _TI._classified_samples(_TI._partially_open_channel(boundary, metrics), ops, metrics, t)
    top = samples.openings.top
    return (outlet_pressure = top.pressure, phi_inflow = top.phi, psi_p_inflow = top.psi_p, psi_q_inflow = top.psi_q,
            resource_inflow = top.resource, resource_wall = samples.resource_dirichlet.bottom,
            resource_outlet = samples.resource_dirichlet.top)
end

@testset "Open-channel boundary data: validation and canonical boundary conditions" begin
    # Defaults: p_Gamma = 0, phi_in = 0, sigma_in = I, c_in = 0, zero
    # diffusive resource flux on both boundaries.
    boundary = OpenChannelBoundaryData()
    bcs = open_channel_boundary_conditions(boundary)
    px = Periodic()
    @test bcs.U === BoundaryConditionSetup(px, px, Dirichlet(0.0), Dirichlet(0.0))
    @test bcs.V === BoundaryConditionSetup(px, px, Dirichlet(0.0), AdvectiveOutflow(nothing))
    @test bcs.correction === BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(0.0))
    for bc in (bcs.phi, bcs.resource, bcs.sigma.xx, bcs.sigma.yy, bcs.sigma.xy)
        @test bc === BoundaryConditionSetup(px, px, Neumann(0.0), AdvectiveOutflow(nothing))
    end
    dirichlet_wall = OpenChannelBoundaryData(resource_wall=Dirichlet(0.5), resource_outlet=Dirichlet(1.0))
    @test open_channel_boundary_conditions(dirichlet_wall).resource.bottom === Dirichlet(nothing)
    # Values owned by the boundary data cannot be evaluated elsewhere.
    @test_throws ArgumentError EulerianFSI.BoundaryConditions.backflow_value(bcs.phi.top, 1)
    @test_throws ArgumentError EulerianFSI.BoundaryConditions.boundary_value(
        open_channel_boundary_conditions(dirichlet_wall).resource.bottom, 1)

    # Inadmissible data are refused on construction.
    @test_throws ArgumentError OpenChannelBoundaryData(phi_inflow=1.5)
    @test_throws ArgumentError OpenChannelBoundaryData(phi_inflow=[0.2, -0.1])
    @test_throws ArgumentError OpenChannelBoundaryData(resource_inflow=-1.0)
    @test_throws ArgumentError OpenChannelBoundaryData(resource_wall=Dirichlet(-0.1))
    @test_throws ArgumentError OpenChannelBoundaryData(resource_outlet=Neumann(0.2))
    @test_throws ArgumentError OpenChannelBoundaryData(resource_outlet=AdvectiveOutflow(1.0))
    @test_throws ArgumentError OpenChannelBoundaryData(outlet_pressure=NaN)
    @test_throws ArgumentError OpenChannelBoundaryData(outlet_pressure="zero")
    # Non-unimodular or non-SPD inflow tensors are refused, never normalized.
    @test_throws ArgumentError OpenChannelBoundaryData(sigma_inflow=(xx=2.0, yy=1.0, xy=0.0))
    @test_throws ArgumentError OpenChannelBoundaryData(sigma_inflow=(xx=1.0 + 1e-10, yy=1.0, xy=0.0))
    @test_throws ArgumentError OpenChannelBoundaryData(sigma_inflow=(xx=-1.0, yy=-1.0, xy=0.0))
    @test_throws ArgumentError OpenChannelBoundaryData(sigma_inflow=(xx=1.0, yy=1.0))
    # Unimodular to rounding is admissible and converted in closed form.
    s = sqrt(2.0)
    sheared = OpenChannelBoundaryData(sigma_inflow=(xx=s, yy=s, xy=1.0))
    N = 4
    _, metrics = _channel_metrics(N)
    samples = _channel_samples(sheared, metrics, 0.0)
    @test all(samples.psi_p_inflow .≈ 0.0)
    @test all(samples.psi_q_inflow .≈ asinh(1.0))
    @test all(sigma_from_psi(samples.psi_p_inflow[1], samples.psi_q_inflow[1]) .≈ (s, s, 1.0))
end

@testset "Open-channel boundary data: number, vector and callable forms" begin
    N = 5
    grid, metrics = _channel_metrics(N)
    # Callable data are evaluated at the column centres, the midpoints of the
    # grid lines accumulated from the cell widths with the origin at x = 0.
    x = _TI._cell_centres(_TI._grid_lines(metrics.dx_c))
    @test x ≈ grid.x_p rtol=4 * eps(Float64)
    t = 0.3
    p(x, t) = sin(2pi * x) + t
    phi(x, t) = 0.5 + 0.4 * cos(2pi * x)
    c(x, t) = 1.0 + x * t
    r = 0.7
    sxx(x, t) = cosh(r) + sinh(r) * cos(2pi * x)
    syy(x, t) = cosh(r) - sinh(r) * cos(2pi * x)
    sxy(x, t) = sinh(r) * sin(2pi * x)
    callable = OpenChannelBoundaryData(outlet_pressure=p, phi_inflow=phi,
        sigma_inflow=(xx=sxx, yy=syy, xy=sxy), resource_inflow=c,
        resource_wall=Dirichlet((x, t) -> 2 + x), resource_outlet=Dirichlet(c))
    vector = OpenChannelBoundaryData(outlet_pressure=p.(x, t), phi_inflow=phi.(x, t),
        sigma_inflow=(xx=sxx.(x, t), yy=syy.(x, t), xy=sxy.(x, t)), resource_inflow=c.(x, t),
        resource_wall=Dirichlet(2 .+ x), resource_outlet=Dirichlet(c.(x, t)))
    a = _channel_samples(callable, metrics, t)
    b = _channel_samples(vector, metrics, t)
    @test a == b
    @test a.outlet_pressure ≈ p.(x, t) rtol=1e-14
    @test a.psi_p_inflow ≈ r .* cos.(2pi .* x) atol=1e-12
    @test a.psi_q_inflow ≈ r .* sin.(2pi .* x) atol=1e-12
    constant = OpenChannelBoundaryData(outlet_pressure=0.2, phi_inflow=0.3, resource_inflow=1.5)
    @test _channel_samples(constant, metrics, t) ==
          _channel_samples(OpenChannelBoundaryData(outlet_pressure=fill(0.2, N), phi_inflow=(x, t) -> 0.3,
                                                   resource_inflow=fill(1.5, N)), metrics, t)
    # Callable data are validated at every evaluation.
    late = OpenChannelBoundaryData(phi_inflow=(x, t) -> t > 1 ? 1.2 : 0.5)
    @test _channel_samples(late, metrics, 0.5).phi_inflow == fill(0.5, N)
    @test_throws ArgumentError _channel_samples(late, metrics, 2.0)
    drift = OpenChannelBoundaryData(sigma_inflow=(xx=(x, t) -> 1.0 + t, yy=1.0, xy=0.0))
    @test_throws ArgumentError _channel_samples(drift, metrics, 0.1)
    @test_throws DimensionMismatch _channel_samples(OpenChannelBoundaryData(phi_inflow=fill(0.1, N + 1)), metrics, 0.0)
end

@testset "Open-channel boundary data: conflicting boundary conditions are refused" begin
    boundary = OpenChannelBoundaryData(resource_wall=Dirichlet(1.0))
    bcs = open_channel_boundary_conditions(boundary)
    @test _TI._validate_open_channel_boundary_conditions(bcs, boundary) === nothing
    # A hand-built copy of the canonical setup is accepted.
    px = Periodic()
    open = BoundaryConditionSetup(px, px, Neumann(0.0), AdvectiveOutflow(nothing))
    manual = FSIBoundaryConditions(
        BoundaryConditionSetup(px, px, Dirichlet(0.0), Dirichlet(0.0)),
        BoundaryConditionSetup(px, px, Dirichlet(0.0), AdvectiveOutflow(nothing)),
        BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(0.0)),
        open,
        BoundaryConditionSetup(px, px, Dirichlet(nothing), AdvectiveOutflow(nothing)),
        (xx=open, yy=open, xy=open),
    )
    @test _TI._validate_open_channel_boundary_conditions(manual, boundary) === nothing
    # Duplicated or conflicting data are refused with the field and side.
    conflicting = FSIBoundaryConditions(bcs.U, bcs.V, bcs.correction,
        BoundaryConditionSetup(px, px, Neumann(0.0), AdvectiveOutflow(0.3)),
        bcs.resource, bcs.sigma)
    err = try
        _TI._validate_open_channel_boundary_conditions(conflicting, boundary)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("top boundary condition of phi", err.msg)
    @test occursin("open_channel_boundary_conditions", err.msg)
    neumann_wall = open_channel_boundary_conditions(OpenChannelBoundaryData())
    @test_throws ArgumentError _TI._validate_open_channel_boundary_conditions(neumann_wall, boundary)
    lid = FSIBoundaryConditions(BoundaryConditionSetup(px, px, Dirichlet(0.0), Dirichlet(1.0)),
        bcs.V, bcs.correction, bcs.phi, bcs.resource, bcs.sigma)
    @test_throws ArgumentError _TI._validate_open_channel_boundary_conditions(lid, boundary)
end

# ------------------------------------------------------------------------------
# Structure-preserving predictor-corrector
# ------------------------------------------------------------------------------

function _pc_models(N; alpha=N, growth=SaturatingResourceGrowth(0.5, 1.0),
                    viscosity=HarmonicPhaseViscosity(0.1, 0.5),
                    diffusivity=HarmonicPhaseDiffusivity(0.05, 0.025),
                    consumption=SaturatingResourceConsumption(0.3, 1.0),
                    elastic=LinearInternalTensorStress(0.5), body_force=NoBodyForce())
    return FSIModels(growth_source=growth, viscosity=viscosity, diffusivity=diffusivity,
                     resource_consumption=consumption, elastic_stress=elastic,
                     phase_field_method=PirozzoliUWCDIPhaseField(alpha), body_force=body_force)
end

function _pc_setup(N; boundary=OpenChannelBoundaryData(), cfl_max=1.0, kwargs...)
    grid, metrics = _channel_metrics(N)
    numerics = IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary, cfl_max=cfl_max))
    context = build_imex_context(metrics, _pc_models(N; kwargs...); numerics=numerics)
    return grid, metrics, context, allocate_imex_workspace(metrics)
end

# Smooth admissible state with a rotating velocity guess, whose outlet
# velocities change sign along Gamma after projection.
function _pc_state(grid, N; swirl=0.3, psi_amplitude=0.4)
    xc, yc = grid.x_p, grid.y_p
    phi = [0.5 + 0.45 * tanh((0.3 - hypot(x - 0.5, y - 0.35)) / 0.1) for x in xc, y in yc]
    c = [1.0 + 0.3 * cos(2pi * x) * y for x in xc, y in yc]
    p = [psi_amplitude * cos(2pi * x) * y for x in xc, y in yc]
    q = [psi_amplitude * sin(2pi * x) * (1 - y) for x in xc, y in yc]
    sxx, syy, sxy = zeros(N, N), zeros(N, N), zeros(N, N)
    sigma_from_psi!(sxx, syy, sxy, p, q)
    U = zeros(N + 1, N)
    V = zeros(N, N + 1)
    for j in 1:N, i in 1:N
        U[i, j] = swirl * sin(2pi * (i - 1) / N) * cos(pi * yc[j])
        V[i, j + 1] = swirl * sin(2pi * xc[i]) * sin(pi * j / N / 2)
    end
    U[N + 1, :] .= U[1, :]
    return FSIState(U, V, phi, c, sxx, syy, sxy)
end

_pc_copy(s::FSIState) = FSIState(copy(s.U), copy(s.V), copy(s.phi), copy(s.resource),
                                 copy(s.sigma_xx), copy(s.sigma_yy), copy(s.sigma_xy))
_pc_fields(s::FSIState) = (s.U, s.V, s.phi, s.resource, s.sigma_xx, s.sigma_yy, s.sigma_xy)
_pc_same(a::FSIState, b::FSIState) = all(isequal(x, y) for (x, y) in zip(_pc_fields(a), _pc_fields(b)))
_pc_cache(work) = (copy(work.predictor_corrector.psi_p), copy(work.predictor_corrector.psi_q),
                   work.predictor_corrector.psi_valid, work.predictor_corrector.psi_reconstructions)

struct _RecordingBodyForce <: EulerianFSI.TransportConstitutive.AbstractBodyForce
    times::Vector{Float64}
    amplitude::Float64
end

# A shear force (not a gradient), so that it is not absorbed by the multipliers.
function EulerianFSI.TransportConstitutive.body_force!(Fx, Fy, model::_RecordingBodyForce, t::Real, metrics::MeshMetrics)
    push!(model.times, Float64(t))
    for j in axes(Fx, 2)
        Fx[:, j] .= model.amplitude * (j - 0.5) / size(Fx, 2)
    end
    fill!(Fy, 0.0)
    return Fx, Fy
end

@testset "Predictor-corrector: scheme, configuration gate and input validation" begin
    @test_throws ArgumentError StructurePreservingPredictorCorrector(cfl_max=0.0)
    @test_throws ArgumentError StructurePreservingPredictorCorrector(cfl_max=1.5)
    @test_throws ArgumentError StructurePreservingPredictorCorrector(cfl_max=NaN)
    @test_throws ArgumentError StructurePreservingPredictorCorrector(cfl_max=Inf)
    @test_throws ArgumentError StructurePreservingPredictorCorrector(max_rejections=-1)
    scheme = StructurePreservingPredictorCorrector()
    @test scheme.cfl_max == 1.0 && scheme.max_rejections == 30
    @test scheme.boundary isa OpenChannelBoundaryData

    N = 5
    grid, metrics, context, work = _pc_setup(N)
    @test context.projection_system === nothing
    @test context.velocity_gradients === nothing
    # The open channel is assembled by the classified operators: walls at
    # y = 0 and pressure faces at y = Ly.
    @test context.scheme_operators isa ClassifiedMACOperators
    @test all(==(:wall), context.scheme_operators.geometry.bottom)
    @test all(==(:pressure), context.scheme_operators.geometry.top)
    numerics = context.numerics
    models = context.models
    bcs = context.bcs
    @test build_imex_context(metrics, bcs, models; numerics=numerics).scheme_operators isa ClassifiedMACOperators
    @test_throws ArgumentError build_imex_context(metrics, models; numerics=IMEXNumerics())

    # Geometry outside the verified configuration.
    refuse(m) = @test_throws ArgumentError build_imex_context(m, models; numerics=numerics)
    refuse(build_mesh_metrics(generate_grid(1.0, 1.0, N, N; stretch_y=:chebyshev_edges); periodic_x=true, periodic_y=false))
    refuse(build_mesh_metrics(generate_grid(1.0, 1.0, N, N + 1); periodic_x=true, periodic_y=false))
    refuse(build_mesh_metrics(generate_grid(2.0, 1.0, N, N); periodic_x=true, periodic_y=false))
    refuse(build_mesh_metrics(generate_grid(1.0, 2.0, N, N); periodic_x=true, periodic_y=false))
    refuse(build_mesh_metrics(generate_grid(1.0, 1.0, N, N); periodic_x=false, periodic_y=false))
    refuse(build_mesh_metrics(generate_grid(1.0, 1.0, 2, 2); periodic_x=true, periodic_y=false))
    # Vector data of the wrong length are refused when the context is built.
    wrong = IMEXNumerics(scheme=StructurePreservingPredictorCorrector(
        boundary=OpenChannelBoundaryData(outlet_pressure=zeros(N - 1))))
    @test_throws DimensionMismatch build_imex_context(metrics, models; numerics=wrong)
    # Other boundary conditions.
    px = Periodic()
    lid = FSIBoundaryConditions(BoundaryConditionSetup(px, px, Dirichlet(0.0), Dirichlet(1.0)),
        bcs.V, bcs.correction, bcs.phi, bcs.resource, bcs.sigma)
    @test_throws ArgumentError build_imex_context(metrics, lid, models; numerics=numerics)
    # Closures outside the whitelist.
    for bad in (
        FSIModels(growth_source=models.growth_source, viscosity=models.viscosity, diffusivity=models.diffusivity,
                  phase_field_method=JainACDIPhaseField(0.2, 0.51 / N)),
        FSIModels(growth_source=models.growth_source, viscosity=models.viscosity, diffusivity=models.diffusivity,
                  phase_field_method=PirozzoliUWCDIPhaseField(N; normal_reconstruction=:youngs)),
        _pc_models(N; viscosity=NoViscosity()),
        _pc_models(N; diffusivity=NoDiffusion()),
        _pc_models(N; growth=ConstantIntrinsicGrowth(0.1)),
        _pc_models(N; growth=SaturatingResourceGrowth(-0.1, 1.0)),
        FSIModels(growth_source=models.growth_source, viscosity=models.viscosity, diffusivity=models.diffusivity,
                  phase_field_method=models.phase_field_method, tensor_relaxation=MaxwellRelaxation(1.0)),
        FSIModels(growth_source=models.growth_source, viscosity=models.viscosity, diffusivity=models.diffusivity,
                  phase_field_method=models.phase_field_method, growth_tensor=DirectionalGrowthTensor(1.0, 0.0)),
    )
        @test_throws ArgumentError build_imex_context(metrics, bad; numerics=numerics)
    end
    @test_throws ArgumentError build_imex_context(metrics, models;
        numerics=IMEXNumerics(scheme=scheme, structure_extension=GeometricStructureExtension(1.0)))
    # alpha = 1 is admissible.
    @test build_imex_context(metrics, _pc_models(N; alpha=1.0); numerics=numerics).scheme_operators isa ClassifiedMACOperators

    # Invalid times and steps are refused before the state is accessed.
    state = _pc_state(grid, N)
    make_velocity_compatible!(state, context, work)
    reference = _pc_copy(state)
    for (t, dt) in ((0.0, 0.0), (0.0, -1e-3), (0.0, NaN), (0.0, Inf), (NaN, 1e-3), (Inf, 1e-3))
        @test_throws ArgumentError integrate_step!(state, t, dt, context, work)
        @test_throws ArgumentError integrate_step_admissible!(state, t, dt, context, work)
    end
    @test _pc_same(state, reference)
    @test !work.predictor_corrector.psi_valid
    # An incompatible velocity is refused with a pointer to the initialization.
    bad = _pc_copy(state)
    bad.V[2, 3] += 0.1
    err = try integrate_step!(bad, 0.0, 1e-3, context, work); nothing catch e; e end
    @test err isa ArgumentError && occursin("make_velocity_compatible!", err.msg)
    bad = _pc_copy(state); bad.V[1, 1] = 1e-3
    @test_throws ArgumentError integrate_step!(bad, 0.0, 1e-3, context, work)
    bad = _pc_copy(state); bad.U[N + 1, 2] += 1e-3
    @test_throws ArgumentError integrate_step!(bad, 0.0, 1e-3, context, work)
end

@testset "Predictor-corrector: compatible initialization" begin
    N = 5
    grid, metrics, context, work = _pc_setup(N)
    ops = context.scheme_operators
    state = _pc_state(grid, N)
    u_init = classified_velocity_vector(ops, state.U, state.V)
    correction = copy(work.correction)
    history = copy(work.structure_preserving.potential_history)
    result = make_velocity_compatible!(state, context, work)
    u0 = classified_velocity_vector(ops, state.U, state.V)
    G0 = zeros(N, N)
    growth_source!(G0, context.models.growth_source, state.phi, state.resource)
    @test result.constraint_linf <= 1e-13
    @test maximum(abs, ops.D * u0 .- vec(G0)) <= 1e-13
    # u_init - u^0 = H p^0 for some p^0: the M-orthogonal projection.
    p0 = Matrix(ops.D * ops.H) \ (ops.D * (u_init .- u0))
    @test maximum(abs, u_init .- u0 .- ops.H * p0) <= 1e-12
    @test all(iszero, state.V[:, 1]) && state.U[N + 1, :] == state.U[1, :]
    # Neither the correction potential nor the pressure history is touched.
    @test isequal(work.correction, correction)
    @test isequal(work.structure_preserving.potential_history, history)
end

@testset "Predictor-corrector: explicit acceleration follows the appendix stencils" begin
    N = 6
    h = 1 / N
    grid, metrics, context, work = _pc_setup(N)
    state = _pc_state(grid, N; swirl=0.7)
    make_velocity_compatible!(state, context, work)
    U, V = state.U, state.V
    phi = state.phi
    p = [0.4 * cos(2pi * x) * (0.3 + y) for x in grid.x_p, y in grid.y_p]
    q = [0.5 * sin(2pi * x) * y^2 for x in grid.x_p, y in grid.y_p]
    G = [0.3 + 0.1 * sin(2pi * x) * y for x in grid.x_p, y in grid.y_p]
    nu = [0.1 + 0.05 * x * y for x in grid.x_p, y in grid.y_p]
    pG = [0.2 + 0.1 * cos(2pi * x) for x in grid.x_p]
    coefficient = 0.5
    w(i) = mod1(i, N)
    Um(i, j) = U[w(i), j]
    Vm(i, j) = j == 0 ? 0.0 : V[w(i), j + 1]
    Ub(i, j) = (Um(i, j) + Um(i + 1, j)) / 2
    Vb(i, j) = (Vm(i, j - 1) + Vm(i, j)) / 2
    function strain(i, j)
        a, b = p[w(i), j], q[w(i), j]
        r = hypot(a, b)
        return cosh(r) - 1 + sinh(r) / r * a, cosh(r) - 1 - sinh(r) / r * a, sinh(r) / r * b
    end
    Txx(i, j) = phi[w(i), j] * coefficient * strain(i, j)[1] - nu[w(i), j] * G[w(i), j]
    Tyy(i, j) = phi[w(i), j] * coefficient * strain(i, j)[2] - nu[w(i), j] * G[w(i), j]
    Txy(i, j) = phi[w(i), j] * coefficient * strain(i, j)[3]
    EX(f, i) = (3 * f(i, N) - f(i, N - 1)) / 2
    That(i, j) = (Txy(i - 1, j) + Txy(i, j)) / 2
    Tcheck(i, j) = j < N ? (Txy(i, j) + Txy(i, j + 1)) / 2 : EX(Txy, i)
    uhat(i, j) = (j == 0 || j == N) ? 0.0 : (Um(i, j) + Um(i, j + 1)) / 2
    vhat(i, j) = (Vm(i - 1, j) + Vm(i, j)) / 2
    qc(i, j) = uhat(i, j) * vhat(i, j)
    Gm(i, j) = G[w(i), j]
    nuG(i, j) = nu[w(i), j] * G[w(i), j]
    Eu = zeros(N, N)
    Ev = zeros(N, N)
    for j in 1:N, i in 1:N
        C = (Ub(i, j)^2 - Ub(i - 1, j)^2) / h + (qc(i, j) - qc(i, j - 1)) / h
        shear = j == 1 ? (That(i, 2) - That(i, 1)) / h :
                j == N ? (That(i, N) - That(i, N - 1)) / h : (That(i, j + 1) - That(i, j - 1)) / (2h)
        Eu[i, j] = -C + (Gm(i - 1, j) + Gm(i, j)) / 2 * Um(i, j) + (Txx(i, j) - Txx(i - 1, j)) / h + shear
        if j < N
            C = (qc(i + 1, j) - qc(i, j)) / h + (Vb(i, j + 1)^2 - Vb(i, j)^2) / h
            Dy = (Tyy(i, j + 1) - Tyy(i, j)) / h + (Tcheck(i + 1, j) - Tcheck(i - 1, j)) / (2h)
            Ev[i, j] = -C + (Gm(i, j) + Gm(i, j + 1)) / 2 * Vm(i, j) + Dy
        else
            C = (Vm(i, N)^2 - Vb(i, N)^2) / (h / 2)
            Dy = (Tyy(i, N) - Tyy(i, N - 1)) / h + (Tcheck(i + 1, N) - Tcheck(i - 1, N)) / (2h)
            Ev[i, j] = -C + Gm(i, N) * Vm(i, N) + Dy + (4 * EX(nuG, i) - 2 * pG[i]) / h
        end
    end
    expected = vcat(vec(Eu), vec(Ev))
    # The explicit acceleration of the scheme at the outlet datum pG: the open
    # channel evaluated as a partially open domain, with the velocity
    # conditions of the evaluation and no wall load.
    boundary = OpenChannelBoundaryData(outlet_pressure=pG)
    ops = context.scheme_operators
    samples = _TI._classified_samples(_TI._partially_open_channel(boundary, metrics), ops, metrics, 0.0)
    bc_U, bc_V = _TI._classified_velocity_conditions(samples, metrics)
    pressure_context = build_imex_context(metrics, context.models;
        numerics=IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary)))
    E = _TI._pc_classified_explicit_acceleration(phi, p, q, G, nu, U, V, 0.0, bc_U, bc_V, zeros(length(expected)),
                                                 samples.openings, pressure_context)
    @test maximum(abs, E .- expected) <= 1e-12 * maximum(abs, expected)

    # Cell-centred velocity gradient of the log kinematics (appendix A.1).
    du_dx, du_dy, dv_dx, dv_dy = velocity_gradient(U, V, metrics, bc_U, bc_V)
    for j in 1:N, i in 1:N
        @test du_dx[i, j] ≈ (Um(i + 1, j) - Um(i, j)) / h atol=1e-12
        @test dv_dy[i, j] ≈ (Vm(i, j) - Vm(i, j - 1)) / h atol=1e-12
        @test dv_dx[i, j] ≈ (Vb(i + 1, j) - Vb(i - 1, j)) / (2h) atol=1e-12
        expected_dy = j == 1 ? 2 * Ub(i, 1) / h : j == N ? -2 * Ub(i, N) / h : (Ub(i, j + 1) - Ub(i, j - 1)) / (2h)
        @test du_dy[i, j] ≈ expected_dy atol=1e-12
    end
end

@testset "Predictor-corrector: each dimensionless coefficient enters once" begin
    N = 5
    grid, metrics = _channel_metrics(N)
    boundary = OpenChannelBoundaryData()
    numerics = IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary))
    phi = [0.5 + 0.4 * sin(2pi * x) * y for x in grid.x_p, y in grid.y_p]
    c = [1.0 + 0.5 * x * y for x in grid.x_p, y in grid.y_p]
    p = [0.3 * x * y for x in grid.x_p, y in grid.y_p]
    q = [0.2 * (1 - x) * y for x in grid.x_p, y in grid.y_p]
    U = zeros(N + 1, N)
    V = zeros(N, N + 1)
    freeze(models) = _TI._pc_freeze(phi, p, q, c, U, V, 0.0,
        build_imex_context(metrics, models; numerics=numerics))
    # Pe only through D = D_r/Pe: doubling Pe halves every conductance.
    Pe = 20.0
    Lambda_D = 0.5
    a = freeze(_pc_models(N; consumption=NoResourceConsumption(), diffusivity=HarmonicPhaseDiffusivity(1 / Pe, Lambda_D / Pe)))
    b = freeze(_pc_models(N; consumption=NoResourceConsumption(), diffusivity=HarmonicPhaseDiffusivity(1 / (2Pe), Lambda_D / (2Pe))))
    @test b.A == a.A ./ 2
    # Re only through nu = mu_r/Re: L, the spherical stress and E_Gamma scale together.
    Re = 10.0
    a = freeze(_pc_models(N; elastic=NoElasticStress(), viscosity=HarmonicPhaseViscosity(1 / Re, 5 / Re)))
    b = freeze(_pc_models(N; elastic=NoElasticStress(), viscosity=HarmonicPhaseViscosity(2 / Re, 10 / Re)))
    @test b.L == 2 .* a.L
    @test b.E == 2 .* a.E
    @test maximum(abs, a.E) > 0
    # Ca only through the elastic coefficient, multiplied by phi once.
    Ca = 4.0
    nu = fill(0.1, N, N)
    G = fill(0.2, N, N)
    T1 = _TI._pc_cell_stress(phi, p, q, G, nu, LinearInternalTensorStress(1 / Ca))
    T0 = _TI._pc_cell_stress(phi, p, q, G, nu, NoElasticStress())
    for k in eachindex(phi)
        r = hypot(p[k], q[k])
        B = (cosh(r) + sinh(r) / r * p[k], cosh(r) - sinh(r) / r * p[k], sinh(r) / r * q[k])
        @test T1[1][k] - T0[1][k] ≈ phi[k] / Ca * (B[1] - 1) rtol=1e-13
        @test T1[2][k] - T0[2][k] ≈ phi[k] / Ca * (B[2] - 1) rtol=1e-13
        @test T1[3][k] ≈ phi[k] / Ca * B[3] rtol=1e-13
        @test T0[1][k] == T0[2][k] == -nu[k] * G[k]
        @test T0[3][k] == 0
    end
end

@testset "Predictor-corrector: rejection, retry and atomic commit" begin
    N = 5
    grid, metrics, context, work = _pc_setup(N)
    state = _pc_state(grid, N; swirl=0.8)
    make_velocity_compatible!(state, context, work)
    integrate_step!(state, 0.0, 1e-3, context, work)        # fills the log cache
    reference = _pc_copy(state)
    cache = _pc_cache(work)
    correction = copy(work.correction)
    history = copy(work.structure_preserving.potential_history)

    # First test: rejected before any evaluation.
    cfl_rate = _TI.transport_cfl_number(state.U, state.V, 1.0, metrics)
    err = try integrate_step!(state, 0.0, 2 / cfl_rate, context, work); nothing catch e; e end
    @test err isa InadmissibleTimeStep && err.stage == 1
    @test err.cfl ≈ 2.0
    @test _pc_same(state, reference) && _pc_cache(work) == cache

    # Retry by halving equals a direct step at the accepted size taken with
    # the same log cache.
    dt = 1.9 / cfl_rate
    direct_work = deepcopy(work)
    retried = _pc_copy(state)
    report, dt_taken, rejections = integrate_step_admissible!(retried, 0.0, dt, context, work)
    @test rejections >= 1 && dt_taken == dt / 2^rejections
    @test report.transport_cfl <= 1 && report.provisional_transport_cfl <= 1
    @test !report.psi_reconstructed
    direct = _pc_copy(reference)
    integrate_step!(direct, 0.0, dt_taken, context, direct_work)
    @test _pc_same(direct, retried)
    # A fresh workspace reconstructs Psi from sigma, which agrees to rounding only.
    fresh = _pc_copy(reference)
    @test integrate_step!(fresh, 0.0, dt_taken, context, allocate_imex_workspace(metrics)).psi_reconstructed
    @test maximum(abs, fresh.phi .- retried.phi) <= 1e-12

    # Second test: from rest, a strong body force produces a provisional
    # velocity that violates the Courant condition.
    times = Float64[]
    _, _, forced, forced_work = _pc_setup(N; body_force=_RecordingBodyForce(times, 400.0))
    rest = _pc_state(grid, N; swirl=0.0)
    make_velocity_compatible!(rest, forced, forced_work)
    rest_reference = _pc_copy(rest)
    err = try integrate_step!(rest, 0.0, 0.2, forced, forced_work); nothing catch e; e end
    @test err isa InadmissibleTimeStep && err.stage == 2 && err.cfl > 1
    @test _pc_same(rest, rest_reference)
    @test !forced_work.predictor_corrector.psi_valid
    @test times == [0.0]                                     # only the evaluation at t^n
    report, dt_taken, rejections = integrate_step_admissible!(rest, 0.0, 0.2, forced, forced_work)
    @test rejections >= 1 && report.provisional_transport_cfl <= 1
    @test forced_work.predictor_corrector.psi_reconstructions == 1

    # The pressure history and the correction potential are never touched.
    @test isequal(work.correction, correction)
    @test isequal(work.structure_preserving.potential_history, history)
    @test isequal(forced_work.correction, zeros(size(forced_work.correction)))
    @test !any(occursin("pressure", string(f)) || occursin("multiplier", string(f))
               for f in fieldnames(PredictorCorrectorStepReport))
end

@testset "Predictor-corrector: data are evaluated at t^n and t^{n+1} only" begin
    N = 4
    times = Float64[]
    pressure_times = Float64[]
    p_gamma(x, t) = (push!(pressure_times, t); 0.1)
    boundary = OpenChannelBoundaryData(outlet_pressure=p_gamma)
    grid, metrics, context, work = _pc_setup(N; boundary=boundary, body_force=_RecordingBodyForce(times, 0.5))
    state = _pc_state(grid, N)
    make_velocity_compatible!(state, context, work)
    @test isempty(times) && isempty(pressure_times)
    t, dt = 0.25, 0.01
    integrate_step!(state, t, dt, context, work)
    @test times == [t, t + dt]
    @test pressure_times == vcat(fill(t, N), fill(t + dt, N))

    # A uniform shift of p_Gamma is absorbed by the multipliers.
    shifted = OpenChannelBoundaryData(outlet_pressure=(x, t) -> 0.1 + 7.0)
    _, _, context_shift, work_shift = _pc_setup(N; boundary=shifted, body_force=_RecordingBodyForce(Float64[], 0.5))
    _, _, context_base, work_base = _pc_setup(N; boundary=OpenChannelBoundaryData(outlet_pressure=0.1),
                                              body_force=_RecordingBodyForce(Float64[], 0.5))
    a = _pc_state(grid, N)
    make_velocity_compatible!(a, context_base, work_base)
    b = _pc_copy(a)
    for n in 0:2
        integrate_step!(a, n * dt, dt, context_base, work_base)
        integrate_step!(b, n * dt, dt, context_shift, work_shift)
    end
    @test maximum(abs, a.U .- b.U) <= 1e-11 && maximum(abs, a.V .- b.V) <= 1e-11
    @test maximum(abs, a.phi .- b.phi) <= 1e-12 && maximum(abs, a.resource .- b.resource) <= 1e-12
end

@testset "Predictor-corrector: bounds, constraints, balances and the log state" begin
    N = 6
    t_data(x, t) = 0.6 + 0.2 * sin(2pi * x) + t
    configurations = (
        (alpha = N, boundary = OpenChannelBoundaryData(phi_inflow=0.3, resource_inflow=1.2,
            sigma_inflow=(xx=cosh(0.4), yy=cosh(0.4), xy=sinh(0.4)))),
        (alpha = 1.0, boundary = OpenChannelBoundaryData(phi_inflow=(x, t) -> 0.5 + 0.5 * sin(2pi * x),
            resource_wall=Dirichlet(0.8), resource_outlet=Dirichlet(t_data), outlet_pressure=(x, t) -> 0.2 * cos(2pi * x))),
        (alpha = N, boundary = OpenChannelBoundaryData(resource_wall=Dirichlet(1.0), resource_inflow=0.5)),
    )
    for config in configurations
        grid, metrics, context, work = _pc_setup(N; alpha=config.alpha, boundary=config.boundary)
        state = _pc_state(grid, N; swirl=0.8)
        make_velocity_compatible!(state, context, work)
        @test any(<(0), state.V[:, N + 1]) && any(>(0), state.V[:, N + 1])
        rate = _TI.transport_cfl_number(state.U, state.V, 1.0, metrics)
        t = 0.0
        for n in 1:6
            report, dt_taken, _ = integrate_step_admissible!(state, t, 0.95 / rate, context, work)
            t += dt_taken
            @test 0.0 <= report.minimum_provisional_phi && report.maximum_provisional_phi <= 1.0
            @test 0.0 <= report.minimum_phi && report.maximum_phi <= 1.0
            @test report.minimum_resource >= 0 && report.minimum_provisional_resource >= 0
            @test report.provisional_constraint_linf <= 1e-12 && report.constraint_linf <= 1e-12
            @test abs(report.phase_balance_defect) <= 1e-14
            @test abs(report.complement_balance_defect) <= 1e-14
            @test report.mixture_balance_defect <= 1e-14
            @test abs(report.resource_balance_defect) <= 1e-13
            @test report.theta == 0.5
            @test report.psi_reconstructed == (n == 1)
            # Psi is authoritative: sigma is its exponential, written once per step.
            pc = work.predictor_corrector
            sxx, syy, sxy = zeros(N, N), zeros(N, N), zeros(N, N)
            sigma_from_psi!(sxx, syy, sxy, pc.psi_p, pc.psi_q)
            @test sxx == state.sigma_xx && syy == state.sigma_yy && sxy == state.sigma_xy
            @test report.maximum_log_tensor_norm == maximum(sqrt.(pc.psi_p .^ 2 .+ pc.psi_q .^ 2))
            @test report.non_spd_cells == 0
            @test report.maximum_abs_sigma_determinant_error <= 64 * eps() * exp(2 * report.maximum_log_tensor_norm)
        end
        @test work.predictor_corrector.psi_reconstructions == 1
    end
end

@testset "Predictor-corrector: the log tensor is reconstructed only after external changes" begin
    N = 4
    grid, metrics, context, work = _pc_setup(N)
    state = _pc_state(grid, N)
    make_velocity_compatible!(state, context, work)
    @test integrate_step!(state, 0.0, 1e-2, context, work).psi_reconstructed
    @test !integrate_step!(state, 1e-2, 1e-2, context, work).psi_reconstructed
    # An external, admissible modification is reconstructed once.
    r = 0.3
    state.sigma_xx .= cosh(r) + sinh(r)
    state.sigma_yy .= cosh(r) - sinh(r)
    state.sigma_xy .= 0.0
    report = integrate_step!(state, 2e-2, 1e-2, context, work)
    @test report.psi_reconstructed
    @test work.predictor_corrector.psi_reconstructions == 2
    # Inadmissible tensors are refused, not normalized; nothing is committed.
    cache = _pc_cache(work)
    state.sigma_xx[2, 2] *= 1.01
    reference = _pc_copy(state)
    @test_throws ArgumentError integrate_step!(state, 3e-2, 1e-2, context, work)
    @test _pc_same(state, reference) && _pc_cache(work) == cache
    state.sigma_xx[2, 2] = -1.0
    @test_throws ArgumentError integrate_step!(state, 3e-2, 1e-2, context, work)
end

@testset "Predictor-corrector: admissibility of external and generated fields" begin
    # External fields must satisfy the assumptions of the analysis exactly.
    # Fields committed by the scheme are recognized by bitwise equality and may
    # carry rounding departures up to the allowance. Nothing is clipped.
    N = 6
    tau = _TI._PC_ROUNDING_ALLOWANCE
    @test tau == 1024 * eps(Float64)
    grid, metrics, context, work = _pc_setup(N)
    base = _pc_state(grid, N)
    make_velocity_compatible!(base, context, work)
    dt = 0.02

    # The exact bounds themselves are admissible.
    edge = _pc_copy(base)
    edge.phi[1, 1] = 0.0; edge.phi[2, 2] = 1.0; edge.resource[3, 3] = 0.0
    w = allocate_imex_workspace(metrics)
    make_velocity_compatible!(edge, context, w)
    @test integrate_step!(edge, 0.0, dt, context, w) isa PredictorCorrectorStepReport

    # External departures, however small, are refused by the step, the
    # initialization and the diagnostic pressure; the state is unchanged.
    for (field, k, value) in ((:phi, 5, -1e-300), (:phi, 7, nextfloat(1.0)), (:resource, 9, -1e-300))
        bad = _pc_copy(base)
        getfield(bad, field)[k] = value
        snapshot = _pc_copy(bad)
        w = allocate_imex_workspace(metrics)
        @test_throws ArgumentError integrate_step!(bad, 0.0, dt, context, w)
        @test_throws ArgumentError make_velocity_compatible!(bad, context, w)
        @test_throws ArgumentError diagnostic_pressure(bad, 0.0, context, w)
        @test _pc_same(bad, snapshot) && !w.predictor_corrector.psi_valid
    end

    # Committed fields are internal; a later modification makes them external.
    state = _pc_copy(base)
    w = allocate_imex_workspace(metrics)
    integrate_step!(state, 0.0, dt, context, w)
    pc = w.predictor_corrector
    @test isequal(state.phi, pc.phi_last) && isequal(state.resource, pc.resource_last)
    modified = _pc_copy(state)
    modified.resource[4] = -1e-300
    @test_throws ArgumentError integrate_step!(modified, dt, dt, context, w)
    @test_throws ArgumentError diagnostic_pressure(modified, dt, context, w)

    # A rounding-level departure of a committed indicator (emulated in the
    # workspace copy) is accepted and used as it is: its frozen consumption
    # coefficient is negative, within the allowance, and is not clipped.
    model = context.models.resource_consumption
    @test _TI._pc_consumption_allowance(model, fill(0.25, N, N), metrics) == 2 * tau * (0.3 / 1.25)
    @test _TI._pc_consumption_allowance(NoResourceConsumption(), fill(0.25, N, N), metrics) == 0.0
    k = argmin(state.phi)
    internal = _pc_copy(state)
    w_internal = deepcopy(w)
    internal.phi[k] = -4 * eps(Float64)
    copyto!(w_internal.predictor_corrector.phi_last, internal.phi)
    make_velocity_compatible!(internal, context, w_internal)
    pci = w_internal.predictor_corrector
    F = _TI._pc_freeze(internal.phi, pci.psi_p, pci.psi_q, internal.resource, internal.U, internal.V, dt, context)
    @test F.consumption[k] == 0.3 * internal.phi[k] / (1.0 + internal.resource[k]) < 0
    @test -F.consumption[k] <= _TI._pc_consumption_allowance(model, internal.resource, metrics)
    report = integrate_step!(internal, dt, dt, context, w_internal)
    @test report.minimum_phi == minimum(internal.phi) >= -tau
    @test isequal(internal.phi, pci.phi_last)

    # Departures beyond the allowance are not attributed to rounding and
    # nothing is committed: with consumption the frozen coefficient is
    # refused, without it the provisional indicator is refused.
    for (consumption, exception, fragment) in (
        (SaturatingResourceConsumption(0.3, 1.0), ArgumentError, "consumption coefficient must be finite and non-negative"),
        (NoResourceConsumption(), DomainError, "provisional indicator leaves [0, 1]"),
    )
        grid, metrics, ctx, w = _pc_setup(N; consumption=consumption)
        forged = _pc_state(grid, N)
        make_velocity_compatible!(forged, ctx, w)
        integrate_step!(forged, 0.0, dt, ctx, w)
        k = argmin(forged.phi)
        forged.phi[k] = -0.01
        copyto!(w.predictor_corrector.phi_last, forged.phi)
        make_velocity_compatible!(forged, ctx, w)
        snapshot = _pc_copy(forged)
        cache = _pc_cache(w)
        err = try
            integrate_step!(forged, dt, dt, ctx, w)
            nothing
        catch e
            e
        end
        @test err isa exception && occursin(fragment, sprint(showerror, err))
        @test _pc_same(forged, snapshot) && isequal(_pc_cache(w), cache)
    end

    # The allowance is absolute for phi and relative to the resource scale for c.
    check(phi, c, scale) = _TI._pc_check_generated_fields(phi, c, scale, "test", 0.0, 0.1)
    @test check([0.0 -tau; 1.0 1 + tau], [0.0, -tau], 1.0) === nothing
    @test_throws DomainError check([-2tau], [1.0], 1.0)
    @test_throws DomainError check([1 + 2tau], [1.0], 1.0)
    @test_throws DomainError check([0.5], [-2tau], 1.0)
    @test check([0.5], [-500tau], 1e3) === nothing
    @test_throws DomainError check([0.5], [-500tau], 1.0)
end

@testset "Predictor-corrector: resource corrector weights" begin
    QQ = Rational{BigInt}
    for x in (0.0, 0.5, 2.0)
        @test _TI._pc_theta(x) == (0.5, 0.5)
    end
    for x in (nextfloat(2.0), 2.5, 3.0, 7.3, 25.0, 1e3, 1e8, 1 / 3 + 5)
        theta, explicit = _TI._pc_theta(x)
        @test theta == 1 - 1 / x && explicit == 1 / x
        @test theta > 0.5
        # (1 - theta) dt lambda = 1 up to the rounding of one division.
        @test abs(QQ(explicit) * QQ(x) - 1) <= QQ(eps()) / 2
    end
    @test_throws ArgumentError _TI._pc_theta(-1.0)
    @test_throws ArgumentError _TI._pc_theta(NaN)
end

@testset "Predictor-corrector: stiff backflow with vacuum keeps the resource non-negative" begin
    N = 6
    boundary = OpenChannelBoundaryData(resource_inflow=0.0, resource_wall=Dirichlet(0.0))
    grid, metrics, context, work = _pc_setup(N; boundary=boundary,
        diffusivity=HarmonicPhaseDiffusivity(10.0, 5.0), consumption=SaturatingResourceConsumption(50.0, 0.1))
    state = _pc_state(grid, N; swirl=0.8)
    state.phi[1, 1] = 0.0
    state.resource[2, N] = 0.0
    state.resource[4, 1] = 0.0
    make_velocity_compatible!(state, context, work)
    @test any(<(0), state.V[:, N + 1]) && any(>(0), state.V[:, N + 1])
    rate = _TI.transport_cfl_number(state.U, state.V, 1.0, metrics)
    # The explicit resource factor I + dt (1 - theta) A^n is entrywise
    # non-negative, with a vanishing diagonal entry in the stiffest cell.
    pc = work.predictor_corrector
    psi_p, psi_q, _ = _TI._pc_current_psi(pc, state)
    Fn = _TI._pc_freeze(state.phi, psi_p, psi_q, state.resource, state.U, state.V, 0.0, context)
    dt = 0.9 / rate
    dt_lambda = dt * maximum(-, diag(Fn.A))
    theta, explicit = _TI._pc_theta(dt_lambda)
    @test dt_lambda > 2 && theta > 0.5
    factor = Matrix(I + (dt * explicit) .* Fn.A)
    @test minimum(diag(factor)) >= -4 * eps()
    @test minimum(factor - Diagonal(diag(factor))) >= 0
    t = 0.0
    for n in 1:4
        report, dt_taken, _ = integrate_step_admissible!(state, t, 0.9 / rate, context, work)
        t += dt_taken
        @test report.dt_lambda > 2 && report.theta == 1 - 1 / report.dt_lambda
        @test report.minimum_provisional_resource >= 0 && report.minimum_resource >= 0
        @test 0.0 <= report.minimum_phi && report.maximum_phi <= 1.0
        @test abs(report.resource_balance_defect) <= 1e-13
    end
end

# ------------------------------------------------------------------------------
# Diagnostic pressure and fixed-grid temporal order
# ------------------------------------------------------------------------------

@testset "Predictor-corrector: diagnostic pressure" begin
    N = 5
    pressure_times = Float64[]
    p_gamma(x, t) = (push!(pressure_times, t); 0.3 + 0.1 * sin(2pi * x) + t)
    grid, metrics, context, work = _pc_setup(N; boundary=OpenChannelBoundaryData(outlet_pressure=p_gamma))
    state = _pc_state(grid, N)
    make_velocity_compatible!(state, context, work)
    for n in 0:2
        integrate_step!(state, n * 0.01, 0.01, context, work)
    end
    empty!(pressure_times)
    reference = _pc_copy(state)
    cache = _pc_cache(work)
    correction = copy(work.correction)
    p1 = diagnostic_pressure(state, 0.03, context, work)
    @test pressure_times == fill(0.03, N)                 # data at the requested time only
    p2 = diagnostic_pressure(state, 0.03, context, work)
    @test p1 == p2 && size(p1) == (N, N) && all(isfinite, p1)
    @test _pc_same(state, reference) && _pc_cache(work) == cache && isequal(work.correction, correction)
    # A pure function of the state and the log cache: another workspace with
    # the same cache gives the same pressure.
    other = allocate_imex_workspace(metrics)
    other_pc, pc = other.predictor_corrector, work.predictor_corrector
    for name in (:psi_p, :psi_q, :sigma_xx_last, :sigma_yy_last, :sigma_xy_last)
        copyto!(getfield(other_pc, name), getfield(pc, name))
    end
    other_pc.psi_valid = true
    @test diagnostic_pressure(state, 0.03, context, other) == p1
    # Without a cache the log tensor is reconstructed, to rounding.
    @test maximum(abs, diagnostic_pressure(state, 0.03, context, allocate_imex_workspace(metrics)) .- p1) <=
          1e-11 * maximum(abs, p1)
    # A uniform shift of p_Gamma shifts the pressure by the same constant and
    # leaves the endpoint tendencies of the state unchanged.
    shifted = OpenChannelBoundaryData(outlet_pressure=(x, t) -> 0.3 + 0.1 * sin(2pi * x) + t + 2.5)
    _, _, context_shift, _ = _pc_setup(N; boundary=shifted)
    @test maximum(abs, diagnostic_pressure(state, 0.03, context_shift, work) .- p1 .- 2.5) <= 1e-11
    # Refused for other schemes and for invalid times.
    @test_throws ArgumentError diagnostic_pressure(state, NaN, context, work)
    four_stage = build_imex_context(metrics, open_channel_boundary_conditions(OpenChannelBoundaryData()),
        FSIModels(); numerics=IMEXNumerics())
    @test_throws ArgumentError diagnostic_pressure(state, 0.0, four_stage, work)
end

@testset "Predictor-corrector: second order in time with the diagnostic pressure" begin
    # Fixture of the accepted temporal-accuracy verification: N = 3, affine
    # material fields, a smooth projected velocity, outflow and inflow data,
    # a time-dependent Dirichlet resource datum and outlet pressure.
    N = 3
    m = N * N
    sigma_in = sigma_from_psi(0.04, -0.03)
    boundary = OpenChannelBoundaryData(
        phi_inflow=0.25,
        sigma_inflow=(xx=sigma_in[1], yy=sigma_in[2], xy=sigma_in[3]),
        resource_inflow=0.8,
        resource_outlet=Dirichlet((x, t) -> 0.6 + 0.1 * t),
        outlet_pressure=(x, t) -> 0.05 * sin(2pi * x) + 0.4 * t,
    )
    grid, metrics = _channel_metrics(N)
    models = FSIModels(
        growth_source=SaturatingResourceGrowth(1.0, 1.0),
        resource_consumption=SaturatingResourceConsumption(0.7, 1.0),
        viscosity=ConstantViscosity(0.04),
        diffusivity=ConstantDiffusivity(0.06),
        elastic_stress=LinearInternalTensorStress(1.0),
        phase_field_method=PirozzoliUWCDIPhaseField(N; delta_normal=0.01),
    )
    numerics = IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary))
    context = build_imex_context(metrics, models; numerics=numerics)
    ops = context.scheme_operators
    W = ops.cell_volume
    DH = Matrix(ops.D * ops.H)
    B = Matrix(ops.H) / DH                               # lift: D B = I
    P = I - B * Matrix(ops.D)                            # projection onto ker D along ran H
    @test maximum(abs, Matrix(ops.D) * B - I) <= 1e-12 && maximum(abs, P * Matrix(ops.H)) <= 1e-12

    phi0 = [0.32 + 0.03 * (i - 1) + 0.04 * (j - 1) for i in 1:N, j in 1:N]
    p0 = [0.09 + 0.013 * (i - 1) - 0.008 * (j - 1) for i in 1:N, j in 1:N]
    q0 = [-0.06 + 0.007 * (j - 1) + 0.006 * (i - 1) for i in 1:N, j in 1:N]
    c0 = [0.5 + 0.11 * (i - 1) + 0.045 * (j - 1) for i in 1:N, j in 1:N]
    sxx, syy, sxy = zeros(N, N), zeros(N, N), zeros(N, N)
    sigma_from_psi!(sxx, syy, sxy, p0, q0)
    # The scheme starts from the validated reconstruction of sigma; the
    # reference starts from the same logarithm.
    template = FSIState(zeros(N + 1, N), zeros(N, N + 1), phi0, c0, sxx, syy, sxy)
    p0, q0, _ = _TI._pc_current_psi(allocate_imex_workspace(metrics).predictor_corrector, template)
    growth(phi, c) = _TI._pc_growth(phi, c, context)
    v0 = P * (0.07 .* sin.((0:2m-1) .+ 0.7))
    u0 = v0 .+ B * vec(growth(phi0, c0))
    arrays(u) = classified_velocity_arrays!(zeros(N + 1, N), zeros(N, N + 1), ops, u)

    function reduced(z, t)
        phi = reshape(z[1:m], N, N)
        p = reshape(z[m+1:2m], N, N)
        q = reshape(z[2m+1:3m], N, N)
        mass = z[3m+1:4m]
        c = reshape(mass ./ W, N, N)
        U, V = arrays(z[4m+1:end] .+ B * vec(growth(phi, c)))
        F = _TI._pc_freeze(phi, p, q, c, U, V, t, context)
        return vcat(vec(F.R), vec(F.Jp), vec(F.Jq), F.A * mass .+ F.s, P * (F.E .+ F.Lu))
    end
    T = 0.008
    function rk4(substeps)
        # Local, so that a second integration does not overwrite the reference.
        local z = vcat(vec(phi0), vec(p0), vec(q0), W .* vec(c0), v0)
        k = T / substeps
        for l in 0:substeps-1
            t = l * k
            k1 = reduced(z, t)
            k2 = reduced(z .+ (k / 2) .* k1, t + k / 2)
            k3 = reduced(z .+ (k / 2) .* k2, t + k / 2)
            k4 = reduced(z .+ k .* k3, t + k)
            z = z .+ (k / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        end
        return z
    end
    z = rk4(512)
    # Change of the reference when its step is doubled, with the resource
    # mass converted to concentration.
    reference_change = maximum(abs, (rk4(256) .- z) .* vcat(ones(3m), 1 ./ W, ones(2m)))
    phi_r = reshape(z[1:m], N, N)
    p_r = reshape(z[m+1:2m], N, N)
    q_r = reshape(z[2m+1:3m], N, N)
    c_r = reshape(z[3m+1:4m] ./ W, N, N)
    G_r = growth(phi_r, c_r)
    U_r, V_r = arrays(z[4m+1:end] .+ B * vec(G_r))
    nu_r = fill(0.04, N, N)
    T_r = _TI._pc_cell_stress(phi_r, p_r, q_r, G_r, nu_r, models.elastic_stress)
    pressure_r = _TI._pc_diagnostic_pressure(phi_r, p_r, q_r, c_r, U_r, V_r, T, context)

    state_errors = Float64[]
    pressure_errors = Float64[]
    for n in (8, 16, 32)
        work = allocate_imex_workspace(metrics)
        U, V = arrays(u0)
        state = FSIState(U, V, copy(phi0), copy(c0), copy(sxx), copy(syy), copy(sxy))
        for l in 0:n-1
            report = integrate_step!(state, l * T / n, T / n, context, work)
            @test report.theta == 0.5
            @test report.constraint_linf <= 1e-13
        end
        pc = work.predictor_corrector
        stress = _TI._pc_cell_stress(state.phi, pc.psi_p, pc.psi_q, growth(state.phi, state.resource),
                                     nu_r, models.elastic_stress)
        push!(state_errors, maximum((
            maximum(abs, state.U .- U_r), maximum(abs, state.V .- V_r),
            maximum(abs, state.phi .- phi_r), maximum(abs, state.resource .- c_r),
            maximum(abs, pc.psi_p .- p_r), maximum(abs, pc.psi_q .- q_r),
            maximum(maximum(abs, a .- b) for (a, b) in zip(stress, T_r)),
        )))
        push!(pressure_errors, maximum(abs, diagnostic_pressure(state, T, context, work) .- pressure_r))
    end
    state_ratios = state_errors[1:2] ./ state_errors[2:3]
    pressure_ratios = pressure_errors[1:2] ./ pressure_errors[2:3]
    @test all(3.7 .< state_ratios .< 4.4)
    @test all(3.7 .< pressure_ratios .< 4.4)
    @test state_errors[3] > 1e3 * eps()                  # well above rounding
    # The reference is converged far below the smallest error measured, so
    # refining it does not change the errors or the ratios.
    @test 0 < reference_change <= 1e-3 * state_errors[3]
end

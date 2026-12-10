using Test
using LinearAlgebra
using EulerianFSI
using EulerianFSI.LogStructureTensor

# Twisted expansion: derivatives, identities, boundary traces, fluxes and the
# sampled force.

const GBT = TwistedExpansionBenchmark
const _expansion_ref = GBT.homogeneous_expansion_reference(Da_g=0.6, Da_c=0.2, K_G=1.0, K_C=1.0, T=1.0)
const _twists = (GBT.TwistedExpansion(:uniform_phase; expansion=_expansion_ref), GBT.TwistedExpansion(:graded_phase))
# Points inside the twist, at its edge, in the collars and on Gamma.
const _points = ([0.55, 0.42], [0.45, 0.33], [0.5 + 0.159, 0.4], [0.62, 0.47], [0.2, 0.9], [0.8, 1.0], [0.05, 0.1])

# Fourth-order central differences with Richardson extrapolation.
_d1(f, x, h) = (8 .* (f(x + h) .- f(x - h)) .- (f(x + 2h) .- f(x - 2h))) ./ (12h)
_d2(f, x, h) = (16 .* (f(x + h) .+ f(x - h)) .- (f(x + 2h) .+ f(x - 2h)) .- 30 .* f(x)) ./ (12h^2)

@testset "Twist bump and stable maps" begin
    @test GBT.twist_bump(0.0) == 1.0 && GBT.twist_bump(1.0) == 0.0 && GBT.twist_bump(1.5) == 0.0
    @test GBT.twist_bump(1 - 2e-3) > 0 && GBT.twist_bump(1 - 1e-3) == 0.0
    # Derivatives stay finite up to the edge.
    for s in (0.99, 0.998, 0.9991, 1.0, 1.2)
        d = GBT.ForwardDiff.derivative(r -> GBT.ForwardDiff.derivative(GBT.twist_bump, r), s)
        @test isfinite(d)
    end
    for z in (0.0, 1e-9, 5e-5, 2e-4, 0.3, -0.2)
        @test GBT.expm1_ratio(z) ≈ (z == 0 ? 1.0 : expm1(big(z)) / big(z)) rtol=4eps()
        @test GBT.log1p_ratio(z) ≈ (z == 0 ? 1.0 : log1p(big(z)) / big(z)) rtol=4eps()
    end
end

@testset "Twisted expansion ($(tw.variant)): motion, labels and derivatives" for tw in _twists
    for x in _points, t in (0.0, 0.35, 0.95)       # differences stay inside [0, T]
        a = GBT.twist_label(tw, t, x)
        @test norm(GBT.twist_motion(tw, t, a) .- x) <= 4eps()
        # Velocity and acceleration against differences of the motion at fixed label.
        tt = max(t, 0.01)
        a = GBT.twist_label(tw, tt, x)
        @test norm(GBT.twist_velocity(tw, x, tt) .- _d1(s -> GBT.twist_motion(tw, s, a), tt, 1e-3)) <= 1e-9
        @test norm(GBT.twist_acceleration(tw, x, tt) .- _d2(s -> GBT.twist_motion(tw, s, a), tt, 1e-3)) <= 1e-7
        # F against differences in the labels.
        F = GBT.twist_deformation(tw, x, tt)
        for k in 1:2
            e = [k == 1, k == 2]
            @test norm(F[:, k] .- _d1(h -> GBT.twist_motion(tw, tt, a .+ h .* e), 0.0, 1e-4)) <= 1e-9
        end
        f = GBT.twist_fields(tw, x, tt)
        expected_J = tw.variant === :uniform_phase ? GBT.expansion_state(_expansion_ref, tt; Re=5.0, Ca=10 / 7).d :
                     exp(0.3 * tt * GBT.phi_label(tw, a[1], a[2]))
        @test f.J ≈ expected_J rtol=1e-13
        @test abs(det(f.B) - 1) <= 1e-14
        @test abs(f.div_u - f.G) <= 1e-13                        # div u = G
        @test norm(GBT.twist_elastic_divergence(tw, x, tt) .- GBT.twist_piola_divergence(tw, x, tt)) <= 1e-11
    end
end

@testset "Twisted expansion ($(tw.variant)): force and kinematics" for tw in _twists
    for x in _points[1:5], t in (0.4, 0.9)
        f = GBT.twist_fields(tw, x, t)
        # Laplacian of u by differences of the exact velocity. Near the edge
        # of the twist the high derivatives are large; the truncation error
        # of the differences decreases as h^4 (about 2e-7 at h = 1e-4).
        lap = zeros(2)
        for k in 1:2
            e = [k == 1, k == 2]
            lap .+= _d2(h -> GBT.twist_velocity(tw, x .+ h .* e, t), 0.0, 1e-4)
        end
        a = GBT.twist_label(tw, t, x)
        acc = _d2(s -> GBT.twist_motion(tw, s, a), t, 1e-3)
        div_el = zeros(2)
        Sx(h) = GBT.twist_fields(tw, x .+ [h, 0.0], t).elastic
        Sy(h) = GBT.twist_fields(tw, x .+ [0.0, h], t).elastic
        dSx, dSy = _d1(Sx, 0.0, 1e-4), _d1(Sy, 0.0, 1e-4)
        div_el = [dSx[1, 1] + dSy[1, 2], dSx[2, 1] + dSy[2, 2]]
        @test norm(GBT.twist_force(tw, x, t) .- (acc .- lap ./ 5.0 .- div_el)) <= 1e-6
        # Material transport of phi and of B = F F^T/J, by differences in t.
        Bt = _d1(s -> GBT.twist_fields(tw, x, s).B, t, 1e-4)
        Bx = _d1(h -> GBT.twist_fields(tw, x .+ [h, 0.0], t).B, 0.0, 1e-4)
        By = _d1(h -> GBT.twist_fields(tw, x .+ [0.0, h], t).B, 0.0, 1e-4)
        Le = f.grad_u .- (f.G / 2) .* [1 0; 0 1]
        @test norm(Bt .+ f.u[1] .* Bx .+ f.u[2] .* By .- (Le * f.B .+ f.B * transpose(Le))) <= 1e-8
        phit = _d1(s -> GBT.twist_fields(tw, x, s).phi, t, 1e-4)
        phix = _d1(h -> GBT.twist_fields(tw, x .+ [h, 0.0], t).phi, 0.0, 1e-4)
        phiy = _d1(h -> GBT.twist_fields(tw, x .+ [0.0, h], t).phi, 0.0, 1e-4)
        @test abs(phit + f.u[1] * phix + f.u[2] * phiy) <= 1e-9
        # Independent closed-form logarithm.
        p, q = GBT.twist_log_tensor(f.B[1, 1], f.B[2, 2], f.B[1, 2])
        @test collect(sigma_from_psi(p, q)) ≈ [f.B[1, 1], f.B[2, 2], f.B[1, 2]] rtol=1e-13
    end
end

@testset "Twisted expansion ($(tw.variant)): traces on Gamma and the volume flux" for tw in _twists
    g0 = 0.3
    for t in (0.25, 0.6, 1.0), x1 in (0.0, 0.13, 0.5, 0.77)
        x = [x1, 1.0]
        f = GBT.twist_fields(tw, x, t)
        X, Y = f.a
        @test f.F[1, 1] == 1.0 && f.F[1, 2] == 0.0             # undisturbed collar: no twist
        @test f.u[1] == 0.0                                      # tangential velocity on Gamma
        if tw.variant === :uniform_phase
            e = GBT.expansion_state(_expansion_ref, t; Re=5.0, Ca=10 / 7)
            @test f.u[2] ≈ e.g rtol=1e-13
            @test f.B ≈ [1 / e.d 0; 0 e.d] rtol=1e-13
            @test f.tau[2, 2] ≈ e.tau_yy rtol=1e-12
            @test f.phi == 1.0 && f.c == e.c
        else
            # Independent quadrature of Y_t = int_0^Y exp(g0 t phi_0(X, s)) ds and of its
            # derivatives in t and X; the outflow is d Y_t/dt at the label, not G.
            A, dA = 0.65 + 0.15cos(2pi * X), -0.3pi * sin(2pi * X)
            integrand(s, w) = GBT.interval_average(z -> w(z) * exp(g0 * t * (A + 0.15z)), 0.0, s, 16) * s
            Yt = integrand(Y, z -> 1.0)
            dYdt = integrand(Y, z -> g0 * (A + 0.15z))
            dYdX = integrand(Y, z -> g0 * t * dA)
            J = exp(g0 * t * (A + 0.15Y))
            @test Yt ≈ 1.0 rtol=1e-13
            @test f.u[2] ≈ dYdt rtol=1e-12
            @test abs(f.u[2] - f.G) > 1e-3                          # not the local growth rate
            @test f.J ≈ J rtol=1e-13
            @test f.F[2, 1] ≈ dYdX rtol=1e-12
            @test f.B[2, 2] ≈ (dYdX^2 + J^2) / J rtol=1e-12
            @test f.tau[2, 2] ≈ f.G / 5 + f.phi / (10 / 7) * (f.B[2, 2] - 1) rtol=1e-12
            @test f.phi ≈ A + 0.15Y rtol=1e-14
            @test f.c == 1.0
            @test f.G ≈ 0.3 * f.phi rtol=1e-14
            @test GBT.twist_resource_source(tw, x, t) ≈ 0.4 * f.phi rtol=1e-14
        end
    end
    # Divergence theorem: outflow through Gamma = int G over the unit square,
    # both from the reference alone (the bump edge is resolved by subcells).
    grid = generate_grid(1.0, 1.0, 16, 16; stretch_x=:uniform, stretch_y=:uniform)
    for t in (0.5, 1.0)
        production = sum(GBT.cell_averages((x, y) -> GBT.twist_fields(tw, [x, y], t).G, grid; n=6, subdivisions=4)) / 256
        outflow = sum(GBT.interval_average(x -> GBT.twist_velocity(tw, [x, 1.0], t)[2], a, a + 1 / 16, 8) for a in 0:1/16:15/16) / 16
        @test abs(outflow - production) <= 1e-9
    end
end

@testset "Quadrature across the twist edge" begin
    tw = _twists[2]
    t = 1.0
    phi(x, y) = GBT.twist_fields(tw, [x, y], t).phi
    # A cell cut by the edge of the twist support.
    x0, x1, y0, y1 = 0.625, 0.6875, 0.375, 0.4375
    values = [sum(GBT.cell_average(phi, x0 + (i - 1) * (x1 - x0) / m, x0 + i * (x1 - x0) / m,
                                   y0 + (j - 1) * (y1 - y0) / m, y0 + j * (y1 - y0) / m, n)
                  for i in 1:m, j in 1:m) / m^2 for (n, m) in ((8, 1), (8, 4), (8, 8), (16, 8))]
    @test abs(values[3] - values[4]) <= 1e-12
    @test abs(values[2] - values[4]) <= 1e-8
end

@testset "Manufactured force sampled at the MAC points" begin
    tw = _twists[1]
    N = 8
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
    model = GBT.ManufacturedBodyForce((x, y, t) -> GBT.twist_force(tw, [x, y], t))
    Fx, Fy = zeros(N + 1, N), zeros(N, N + 1)
    GBT.body_force!(Fx, Fy, model, 0.5, metrics)
    xu, yu, xv, yv = GBT.mac_points(metrics)
    @test xu == grid.x_u && yu == grid.y_p && xv == grid.x_p && yv == grid.y_v
    @test Fx[3, 4] == GBT.twist_force(tw, [xu[3], yu[4]], 0.5)[1]
    @test Fy[5, N + 1] == GBT.twist_force(tw, [xv[5], 1.0], 0.5)[2]          # outlet row on Gamma
    @test Fx[N + 1, :] ≈ Fx[1, :] rtol=1e-14
    GBT.body_force!(Fx, Fy, model, 0.5, metrics)
    @test model.evaluations == 1                                            # cached stage time
    GBT.body_force!(Fx, Fy, model, 0.75, metrics)
    @test model.evaluations == 2
end

@testset "Small-strain stress of the logarithm" begin
    # exp(Psi) - I = (cosh l - 1) I + (sinh l / l) Psi with l = |(p, q)|, by
    # its series in BigFloat; the strain must be accurate relative to l.
    for l in (1e-12, 1e-8, 1e-5, 1e-3, 0.1), angle in (0.3, 2.1)
        p, q = l * cos(angle), l * sin(angle)
        exx, eyy, exy = elastic_strain_from_psi(p, q)
        L = big(l)
        c1 = sum(L^(2k) / factorial(big(2k)) for k in 1:12)
        s1 = sum(L^(2k) / factorial(big(2k + 1)) for k in 0:12)
        @test abs(exx - (c1 + s1 * big(p))) <= 4eps() * l
        @test abs(eyy - (c1 - s1 * big(p))) <= 4eps() * l
        @test abs(exy - s1 * big(q)) <= 4eps() * l
    end
end

@testset "Uniform-phase twisted expansion runs" begin
    p = GBT.twisted_expansion_parameters()
    p["T"] = 0.5
    tw = GBT.twisted_reference(p)
    sim0, init = GBT.build_twisted_expansion(p, tw; N=8, steps=16)
    @test init.constraint_linf <= 1e-13 && init.projection_change_max <= 1e-12   # exact face means are compatible
    z0 = GBT.semidiscrete_state(sim0)
    z = GBT.semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=1024)
    zc = GBT.semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=512)
    change = maximum(maximum(abs, getfield(z, f) .- getfield(zc, f)) for f in fieldnames(GBT.SemidiscreteState))
    states = Float64[]
    for steps in (16, 32, 64, 128)
        sim, _ = GBT.build_twisted_expansion(p, tw; N=8, steps=steps)
        result = GBT.run_fixed_steps!(sim, p["T"])
        @test result.status === :completed && result.stats["theta_max"] == 0.5
        @test result.stats["phi_min"] == 1.0 == result.stats["phi_max"]
        @test result.stats["mixture_defect"] <= 1e-13 && result.stats["resource_defect"] <= 1e-13
        @test sim.context.models.body_force.evaluations == steps + 1                # one per new stage time
        push!(states, GBT.semidiscrete_errors(sim, z).state)
    end
    # At this resolution the ratios are pre-asymptotic (about 2.6, 2.9, 3.2):
    # the errors decrease and the ratios increase without exceeding 4.
    ratios = states[1:end-1] ./ states[2:end]
    @test issorted(states; rev=true) && issorted(ratios) && all(ratios .< 4.2)
    @test change <= 1e-3 * minimum(states)
    # Against the exact solution the twist (radius 1.3 cells at N = 8) is not
    # resolved; the errors are only required to be finite here.
    sim, _ = GBT.build_twisted_expansion(p, tw; N=8, steps=16)
    GBT.run_fixed_steps!(sim, p["T"])
    e = GBT.twisted_expansion_errors(sim, tw, p)
    @test all(isfinite, values(e)) && e.phi == 0.0
end

@testset "Graded-phase twisted expansion runs" begin
    p = GBT.twisted_expansion_parameters()
    p["phase"] = "graded"
    p["T"] = 0.1
    tw = GBT.twisted_reference(p)
    @test tw.variant === :graded_phase
    for (Pe, stiff) in ((10.0, false), (1e-3, true))
        p["Pe"] = Pe
        sim, init = GBT.build_twisted_expansion(p, tw; N=8, steps=8)
        @test init.constraint_linf <= 1e-13 && init.projection_change_max <= 1e-12
        source = sim.context.numerics.scheme.boundary.resource_source
        rows = []
        status, _ = GBT.advance!(sim, p["T"]; on_step=(s, r, dt) -> push!(rows, r))
        @test status === :completed
        @test all(r.theta > 0.5 for r in rows) == stiff
        @test all(r.minimum_resource >= 0 && r.minimum_provisional_resource >= 0 for r in rows)
        @test all(abs(r.resource_balance_defect) <= 1e-12 for r in rows)
        # The injection equals the exact cell means at the stage times.
        @test source.evaluations == 9                                   # cached across steps
        means = GBT.cell_averages((x, y) -> GBT.twist_resource_source(tw, [x, y], p["T"]), sim.grid;
                                  n=p["source_quadrature_points"], subdivisions=p["source_quadrature_subdivisions"])
        @test rows[end].ledger.resource_source[2] ≈ sum(means) / 64 rtol=1e-14
        @test sim.ledger["resource_source"] > 0
        # The nutrient stays at c = 1 up to the discretization error.
        @test maximum(abs, sim.state.resource .- 1) <= 1e-4
    end
end

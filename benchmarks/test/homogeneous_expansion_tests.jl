using Test
using EulerianFSI

# Homogeneous expansion: the independent reference, the semi-discrete
# reference and short runs of the case.

const GBH = HomogeneousExpansionBenchmark

@testset "Homogeneous expansion reference" begin
    ref = GBH.homogeneous_expansion_reference(Da_g=0.6, Da_c=0.2, K_G=1.0, K_C=1.0, c0=1.0, T=1.0)
    @test ref.refinement_change <= 1e-20
    @test ref.identity_defect <= 1e-20                 # d = (Da_c + Da_g c0)/(Da_c + Da_g c)
    @test issorted(ref.c; rev=true) && issorted(ref.d)
    # The ODEs, checked with centred differences of the interpolated solution.
    Re, Ca = 5.0, 10 / 7
    e(t) = GBH.expansion_state(ref, t; Re=Re, Ca=Ca)
    for t in (0.1, 0.37, 0.9)
        h = 1e-4
        dc = (e(t + h).c - e(t - h).c) / 2h
        dd = (e(t + h).d - e(t - h).d) / 2h
        dg = (e(t + h).g - e(t - h).g) / 2h
        s = e(t)
        consumption = 0.2 * s.c / (1 + s.c)
        @test abs(dc - (-consumption - s.c * s.g)) <= 1e-8
        @test abs(dd - s.g * s.d) <= 1e-8
        @test abs(dg - s.gprime) <= 1e-8
        # Momentum: the material acceleration of v = g y is (g' + g^2) y and
        # equals -dp/dy for p = a (1 - y^2) with a = (g' + g^2)/2.
        for y in (0.2, 0.7)
            @test (s.gprime * y + (s.g * y) * s.g) ≈ 2 * s.pressure_coefficient * y rtol=1e-14
        end
        @test s.tau_yy ≈ s.g / Re + (s.d - 1) / Ca
        @test exp(-s.psi_p) ≈ s.d
    end
    # Without consumption the identity is not available and is reported as NaN.
    @test isnan(GBH.homogeneous_expansion_reference(Da_g=0.6, Da_c=0.0, K_G=1.0, K_C=1.0, T=0.1).identity_defect)
    @test_throws ArgumentError GBH.homogeneous_expansion_reference(Da_g=0.6, Da_c=0.2, K_G=0.0, K_C=1.0)
    @test_throws DomainError GBH.expansion_state(ref, 1.5; Re=Re, Ca=Ca)
end

@testset "Exact cell averages of the diffusion control" begin
    grid = generate_grid(1.0, 1.0, 8, 8; stretch_x=:uniform, stretch_y=:uniform)
    t, Pe = 0.03, 0.7
    A = GBH.diffusion_cosine_cell_averages(grid, t; Pe=Pe)
    B = GBH.cell_averages((x, y) -> 1 + 0.9 * exp(-pi^2 * t / Pe) * cos(pi * y), grid; n=8)
    @test maximum(abs, A .- B) <= 1e-14
end

function _short_expansion(; T=0.25)
    p = GBH.homogeneous_expansion_parameters()
    p["T"] = T
    ref = GBH.homogeneous_expansion_reference(Da_g=p["Da_g"], Da_c=p["Da_c"], K_G=p["K_G"], K_C=p["K_C"], T=T)
    return p, ref
end

@testset "Homogeneous expansion runs" begin
    p, ref = _short_expansion()
    sim, init = GBH.build_homogeneous_expansion(p, ref; N=8, steps=16)
    @test init.constraint_linf <= 1e-13 && init.projection_change_max <= 1e-13
    result = GBH.run_fixed_steps!(sim, p["T"])
    @test result.status === :completed && result.steps == 16 && result.rejections == 0
    @test sim.controller.t === p["T"]
    @test result.stats["theta_min"] == 0.5 == result.stats["theta_max"]
    @test result.stats["phi_min"] == 1.0 == result.stats["phi_max"]
    @test result.stats["constraint"] <= 1e-12
    @test result.stats["mixture_defect"] <= 1e-13 && result.stats["resource_defect"] <= 1e-13
    e = GBH.homogeneous_expansion_errors(sim, ref, p)
    @test e.phi == 0.0 && e.U <= 1e-13
    @test e.state <= 1e-5 && e.pressure <= 1e-3
    # The accumulated ledgers close over the run.
    L = sim.ledger
    @test abs(L["phase_change"]) <= 1e-14 && abs(L["phase_production"] - L["phase_outflow"]) <= 1e-13
    flux = L["resource_source"] - L["resource_consumption"] - L["resource_advective_outflow"] -
           L["resource_diffusive_wall"] - L["resource_diffusive_outlet"]
    @test abs(L["resource_change"] - flux) <= 1e-13
    @test abs(L["resource_diffusive_wall"]) <= 1e-13 && abs(L["resource_diffusive_outlet"]) <= 1e-13
end

@testset "Second order in time against the semi-discrete reference" begin
    p, ref = _short_expansion()
    sim0, _ = GBH.build_homogeneous_expansion(p, ref; N=8, steps=8)
    z0 = GBH.semidiscrete_state(sim0)
    z = GBH.semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=512)
    zc = GBH.semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=256)
    change = maximum(maximum(abs, getfield(z, f) .- getfield(zc, f)) for f in fieldnames(GBH.SemidiscreteState))
    # The reference satisfies the constraint exactly up to rounding.
    F = predictor_corrector_tendencies(z.phi, z.psi_p, z.psi_q, z.resource, z.U, z.V, p["T"], sim0.context)
    @test maximum(abs, F.D * F.u .- vec(F.G)) <= 1e-12
    states = Float64[]
    pressures = Float64[]
    for steps in (8, 16, 32)
        sim, _ = GBH.build_homogeneous_expansion(p, ref; N=8, steps=steps)
        @test GBH.run_fixed_steps!(sim, p["T"]).status === :completed
        e = GBH.semidiscrete_errors(sim, z)
        push!(states, e.state)
        push!(pressures, e.pressure)
    end
    @test all(3.8 .< states[1:2] ./ states[2:3] .< 4.2)
    @test all(3.8 .< pressures[1:2] ./ pressures[2:3] .< 4.2)
    @test change <= 1e-3 * minimum(states)
end

@testset "Diffusion control" begin
    p = GBH.homogeneous_expansion_parameters()
    for Pe in (1.0, 0.01)
        sim, init = GBH.build_diffusion_control(p; N=8, steps=8, Pe=Pe, T=0.02)
        result = GBH.run_fixed_steps!(sim, 0.02)
        @test result.status === :completed
        e = GBH.diffusion_control_errors(sim, Pe)
        @test e.velocity_max == 0.0 && e.phi == 0.0
        @test result.stats["resource_min"] > 0
        @test e.resource_max <= 2e-2
        Pe == 0.01 && @test result.stats["theta_min"] > 0.9
    end
end

@testset "Homogeneous expansion on x-periodic rectangles" begin
    # On [0, Lx] x [0, Ly] the exact solution has V = g y and
    # p = a (Ly^2 - y^2), with the resource and the logarithm of the unit
    # square. A wider domain repeats the square, so its errors coincide with
    # the square's to rounding. On a taller one the resource and the logarithm
    # are again those of the square, and the velocity error, |g_h - g| y, scales
    # with Ly.
    p = GBH.homogeneous_expansion_parameters()
    T, steps, h = 0.5, 32, 1 / 8
    ref = GBH.homogeneous_expansion_reference(Da_g=p["Da_g"], Da_c=p["Da_c"], K_G=p["K_G"], K_C=p["K_C"],
                                              c0=p["c0"], T=T)
    Re, Ca = p["Re"], p["Ca"]
    exact(t) = GBH.expansion_state(ref, t; Re=Re, Ca=Ca)
    function expansion_errors(Lx, Ly)
        Nx, Ny = round(Int, Lx / h), round(Int, Ly / h)
        grid = generate_grid(Lx, Ly, Nx, Ny; stretch_x=:uniform, stretch_y=:uniform)
        metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
        boundary = OpenChannelBoundaryData(outlet_pressure=0.0, phi_inflow=1.0,
            sigma_inflow=(xx=(x, t) -> 1 / exact(t).d, yy=(x, t) -> exact(t).d, xy=0.0),
            resource_inflow=(x, t) -> exact(t).c)
        models = FSIModels(growth_source=SaturatingResourceGrowth(p["Da_g"], p["K_G"]),
            resource_consumption=SaturatingResourceConsumption(p["Da_c"], p["K_C"]),
            viscosity=ConstantViscosity(1 / Re), diffusivity=ConstantDiffusivity(1 / p["Pe"]),
            elastic_stress=LinearInternalTensorStress(1 / Ca),
            phase_field_method=PirozzoliUWCDIPhaseField(1 / h; delta_normal=p["delta_normal"]))
        context = build_imex_context(metrics, models;
                                     numerics=IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary)))
        work = allocate_imex_workspace(metrics)
        g0 = exact(0.0).g
        state = FSIState(zeros(Nx + 1, Ny), [g0 * y for x in grid.x_p, y in grid.y_v], ones(Nx, Ny),
                         fill(p["c0"], Nx, Ny), ones(Nx, Ny), ones(Nx, Ny), zeros(Nx, Ny))
        make_velocity_compatible!(state, context, work)
        for n in 0:steps-1
            integrate_step!(state, n * T / steps, T / steps, context, work)
        end
        e = exact(T)
        cache = predictor_corrector_cache(work)
        pressure = diagnostic_pressure(state, T, context, work)
        return (phi = maximum(abs, state.phi .- 1),
                c = maximum(abs, state.resource .- e.c),
                U = maximum(abs, state.U),
                V = maximum(abs, state.V .- [e.g * y for x in grid.x_p, y in grid.y_v]),
                psi = max(maximum(abs, cache.psi_p .- e.psi_p), maximum(abs, cache.psi_q)),
                p = maximum(abs, pressure .- [e.pressure_coefficient * (Ly^2 - y^2) for x in grid.x_p, y in grid.y_p]))
    end
    square, wide, tall = expansion_errors(1.0, 1.0), expansion_errors(2.0, 1.0), expansion_errors(1.0, 2.0)
    @test square.phi == wide.phi == tall.phi == 0.0
    @test max(square.U, wide.U, tall.U) <= 1e-13
    @test square.c > 1e-7 && square.p > 1e-5                  # errors well above rounding
    for f in (:c, :V, :psi, :p)
        @test abs(getfield(wide, f) - getfield(square, f)) <= 1e-13
    end
    @test abs(tall.c - square.c) <= 1e-13 && abs(tall.psi - square.psi) <= 1e-13
    @test 1.999 < tall.V / square.V < 2.001
    # The pressure error of the taller domain is that of the square to within 1%.
    @test 0.99 < tall.p / square.p < 1.01
end

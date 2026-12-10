using Test
using LinearAlgebra
using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.Operators: divergence

# Elastic disk growing in a lid-driven cavity with an aperture (partially open
# domain): the three configurations, the compatible initialization with
# growth, the semi-discrete reference without gauge, fixed-grid temporal
# convergence across the join of the lid ramp, and short runs.

const GBO = OpenCavityBenchmark

_open_small(; configuration="growing") =
    (p = GBO.open_cavity_parameters(); p["configuration"] = configuration; p)

@testset "Open cavity: configurations, lid and aperture" begin
    p = _open_small()
    @test GBO.open_cavity_parameters()["configuration"] == "growing"
    @test [GBO.open_cavity_growth_rate(_open_small(configuration=c)) for c in ("control", "growing", "faster")] ==
          [0.0, 0.05, 0.10]
    @test_throws ArgumentError GBO.open_cavity_growth_rate(_open_small(configuration="fast"))
    lid = GBO.open_cavity_lid_velocity(p)
    ramp = p["lid_ramp_time"]
    @test ramp == 0.5
    @test lid(0.0, 1.0) == 0.0 && lid(1.0, 1.0) == 0.0              # zero at the corners
    @test lid(0.5, 0.0) == 0.0 && lid(0.5, ramp) == 1.0 && lid(0.5, 3.0) == 1.0
    @test lid(0.5, ramp / 2) ≈ sin(pi / 4)^2
    # R is continuously differentiable at the end of the ramp: R'(t_r) = 0 from both sides.
    k = 1e-6
    @test abs((lid(0.5, ramp) - lid(0.5, ramp - k)) / k) <= 1e-5
    @test (lid(0.5, ramp + k) - lid(0.5, ramp)) / k == 0
    for (N, faces) in ((8, [4, 5]), (16, [7, 8, 9, 10]))
        sim, _ = GBO.build_open_cavity(p; N=N)
        boundary = sim.context.numerics.scheme.boundary
        @test boundary isa PartiallyOpenBoundaryData && boundary.top_opening === nothing
        @test boundary.bottom_opening.intervals == [(0.375, 0.625)]
        @test boundary.resource_top === Dirichlet(1.0) && boundary.resource_bottom === Neumann(0.0)
        ops = sim.context.scheme_operators
        @test findall(==(:pressure), ops.geometry.bottom) == faces
        @test all(==(:bottom), ops.pressure_side)
        @test sim.context.models.growth_source.rate == 0.05
    end
end

@testset "Open cavity: compatible initialization with growth" begin
    norms = Float64[]
    for configuration in ("control", "growing", "faster")
        sim, init = GBO.build_open_cavity(_open_small(configuration=configuration); N=16)
        @test init.constraint_linf <= 1e-13
        @test init.quadrature_error <= 1e-6
        # Discrete divergence theorem: net outflow through the aperture = <G>.
        @test abs(init.aperture_outflow - init.growth_integral) <= 1e-14
        ops = sim.context.scheme_operators
        flux = classified_boundary_velocity_flux(ops, sim.state.U, sim.state.V)
        @test flux.left == 0 && flux.right == 0 && flux.top == 0
        @test all(==(0.0), sim.state.V[setdiff(1:16, 7:10), 1])
        push!(norms, init.correction_norm)
        if configuration == "control"
            @test init.growth_integral == 0 && all(==(0.0), sim.state.U) && all(==(0.0), sim.state.V)
        else
            @test init.growth_integral > 0 && all(<(0), sim.state.V[7:10, 1])   # outflow through the aperture
        end
    end
    # The projection of the fluid at rest is linear in G, which is linear in Da_g.
    @test norms[1] == 0 && abs(norms[3] / norms[2] - 2) <= 1e-12
end

@testset "Open cavity: the semi-discrete reference without gauge" begin
    sim, _ = GBO.build_open_cavity(_open_small(); N=8)
    ops = sim.context.scheme_operators
    @test !BenchmarkUtilities._is_closed(ops)
    z0 = GBO.semidiscrete_state(sim)
    z = GBO.semidiscrete_reference(sim.context, z0, 0.0, 0.25; substeps=64)
    G = zeros(8, 8)
    EulerianFSI.GrowthModels.growth_source!(G, sim.context.models.growth_source, z.phi, z.resource)
    @test maximum(abs, divergence(z.U, z.V, sim.metrics) .- G) <= 1e-12
    @test all(==(0.0), z.U[1, :]) && all(==(0.0), z.U[end, :]) && all(==(0.0), z.V[:, end])
    @test all(==(0.0), z.V[[1, 2, 3, 6, 7, 8], 1]) && all(<(0), z.V[4:5, 1])
    @test classified_boundary_velocity_flux(ops, z.U, z.V).total ≈ GBO.cell_integral(G, sim.metrics) rtol=1e-12
    # The semi-discrete pressure is the diagnostic pressure of the scheme.
    reference_pressure = GBO.semidiscrete_pressure(sim.context, z, 0.25)
    state = GBO.semidiscrete_fsi_state(z)
    work = allocate_imex_workspace(sim.metrics)
    @test maximum(abs, diagnostic_pressure(state, 0.25, sim.context, work) .- reference_pressure) <=
          1e-10 * maximum(abs, reference_pressure)
    # No gauge: a uniform shift of the aperture pressure shifts the pressure.
    q = _open_small()
    q["outlet_pressure"] = 1.0
    shifted, _ = GBO.build_open_cavity(q; N=8)
    p0 = diagnostic_pressure(sim.state, 0.0, sim.context, sim.work)
    p1 = diagnostic_pressure(shifted.state, 0.0, shifted.context, shifted.work)
    @test maximum(abs, p1 .- p0 .- 1) <= 1e-12
end

@testset "Open cavity: fixed-grid temporal convergence across the join of the lid ramp" begin
    # The ramp ends at t_r = 0.125, a step endpoint of every run, inside the
    # interval [0, 0.25]: R'' jumps there.
    p = _open_small()
    p["lid_ramp_time"] = 0.125
    N, T = 8, 0.25
    sim0, _ = GBO.build_open_cavity(p; N=N, settings=GBO.cavity_fixed_steps(T, 8))
    z0 = GBO.semidiscrete_state(sim0)
    z = GBO.semidiscrete_reference(sim0.context, z0, 0.0, T; substeps=1024)
    zc = GBO.semidiscrete_reference(sim0.context, z0, 0.0, T; substeps=512)
    change = maximum(maximum(abs, getfield(z, f) .- getfield(zc, f)) for f in fieldnames(GBO.SemidiscreteState))
    errors = []
    for steps in (8, 16, 32, 64)
        sim, _ = GBO.build_open_cavity(p; N=N, settings=GBO.cavity_fixed_steps(T, steps))
        result = GBO.run_fixed_steps!(sim, T)
        @test result.status === :completed && result.steps == steps && result.rejections == 0
        @test result.stats["theta_max"] == 0.5
        @test result.stats["constraint"] <= 1e-11
        push!(errors, GBO.cavity_semidiscrete_errors(sim, z))
    end
    # Complete state (phi, Psi, c, u), stress sigma = exp(Psi) and diagnostic
    # pressure. Measured ratios: state 4.146, 4.142, 4.092; stress 4.453,
    # 4.301, 4.175; pressure 4.490, 4.351, 4.188. The ratios approach 4 from
    # above: the joins of the transport (face sign and limiter branch changes)
    # are numerous on this coarse grid.
    for key in (:state, :sigma, :pressure)
        e = [getfield(x, key) for x in errors]
        ratios = e[1:end-1] ./ e[2:end]
        @test all(3.6 .<= ratios .<= 4.6)
        @test abs(ratios[end] - 4) <= 0.2
    end
    @test change <= 1e-5 * minimum(x.state for x in errors)
end

@testset "Open cavity: short runs of the three configurations" begin
    changes = Float64[]
    for configuration in ("control", "growing", "faster")
        p = _open_small(configuration=configuration)
        p["N"] = 16
        sim, _ = GBO.build_open_cavity(p)
        phase0 = GBO.cell_integral(sim.state.phi, sim.metrics)
        aperture = 7:10
        walls = setdiff(1:16, aperture)
        reports = []
        inflow = 0
        signatures = [GBO.transport_branch_signature(sim)]
        status, _ = GBO.advance!(sim, 0.5; on_step=function (s, r, dt)
            push!(reports, r)
            inflow += count(>(0), s.state.V[aperture, 1])
            push!(signatures, GBO.transport_branch_signature(s))
            @test all(==(0.0), s.state.V[walls, 1]) && all(==(0.0), s.state.V[:, 17])
            @test all(==(0.0), s.state.U[1, :]) && all(==(0.0), s.state.U[17, :])
        end)
        @test status === :completed && sim.controller.t == 0.5 && sim.controller.rejections == 0
        @test all(r.theta == 0.5 for r in reports)
        # Volumetric-growth compatibility at every stage: net outflow = <G>.
        for r in reports, j in 1:3
            @test abs(r.ledger.mixture_outflow[j] - r.ledger.growth_production[j]) <= 1e-12
        end
        @test !any(haskey(r.ledger, :gauge_multiplier) for r in reports)
        @test maximum(max(r.constraint_linf, r.provisional_constraint_linf) for r in reports) <= 1e-10
        @test maximum(abs(r.phase_balance_defect) for r in reports) <= 1e-14
        @test maximum(abs(r.complement_balance_defect) for r in reports) <= 1e-14
        @test maximum(abs(r.resource_balance_defect) for r in reports) <= 1e-14
        @test all(r.minimum_phi >= 0 && r.maximum_phi <= 1 && r.minimum_resource >= 0 for r in reports)
        @test all(r.non_spd_cells == 0 for r in reports)
        # Only the lid side has Dirichlet resource data: no diffusive transfer
        # through the aperture.
        @test all(r.ledger.resource_diffusive_outlet == (0.0, 0.0) for r in reports)
        @test abs(sim.ledger["mixture_production"] - sim.ledger["mixture_outflow"]) <= 1e-13
        change = GBO.cell_integral(sim.state.phi, sim.metrics) - phase0
        @test abs(change - (sim.ledger["phase_production"] - sim.ledger["phase_outflow"])) <= 1e-14
        push!(changes, change)
        if configuration == "control"
            @test maximum(maximum(abs, r.ledger.mixture_outflow) for r in reports) <= 1e-12
            @test inflow > 0                                     # the lid drives flow in through the aperture
            @test any(GBO.count_branch_changes(a, b).aperture > 0 for (a, b) in zip(signatures[1:end-1], signatures[2:end]))
        else
            @test all(r.ledger.growth_production[1] > 0 for r in reports)
        end
        row = GBO.open_cavity_series_row(sim, Dict{String,Float64}())
        @test Set(keys(row)) == Set(GBO.OPEN_CAVITY_SERIES_COLUMNS)
        @test row["aperture_outflow"] ≈ row["growth_integral"] atol=1e-13
    end
    # The volume of the body grows with the growth rate; the control keeps it
    # up to the indicator carried out through the aperture.
    @test abs(changes[1]) <= 1e-10 && 0 < changes[2] < changes[3]
end

@testset "Open cavity: branch signature of the transport" begin
    sim, _ = GBO.build_open_cavity(_open_small(); N=8)
    GBO.advance!(sim, 0.02)
    a = GBO.transport_branch_signature(sim)
    @test GBO.count_branch_changes(a, a) == (aperture = 0, faces = 0, limiter = 0)
    @test length(a.aperture) == 2 && all(==(-1.0), a.aperture)
    flipped = deepcopy(sim)
    flipped.state.V[4, 1] = -flipped.state.V[4, 1]
    b = GBO.transport_branch_signature(flipped)
    c = GBO.count_branch_changes(a, b)
    @test c.aperture == 1 && c.faces == 1
end

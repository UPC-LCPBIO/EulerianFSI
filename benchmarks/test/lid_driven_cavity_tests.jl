using Test
using LinearAlgebra
using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.Operators: divergence

# Elastic disk in a lid-driven cavity (closed domain, no growth): the two lid
# configurations, the gauged semi-discrete reference, fixed-grid temporal
# convergence with the smooth lid, and short runs of both configurations.

const GBC = LidDrivenCavityBenchmark

_cavity_small(; configuration="impulsive", solid=true) =
    (p = GBC.lid_driven_cavity_parameters(); p["configuration"] = configuration; p["solid"] = solid; p)

@testset "Lid-driven cavity: the two lid configurations are kept apart" begin
    p = _cavity_small()
    @test p["configuration"] == "impulsive"                    # the default is the literature setting
    @test (p["Re"], p["Ca"], p["Lambda_mu"], p["radius"], p["center_x"], p["center_y"]) == (100.0, 10.0, 1.0, 0.2, 0.6, 0.5)
    @test p["output_times"] == [0.0, 1.17, 2.34, 3.52, 4.69, 5.86, 7.03, 8.20]
    @test GBC.cavity_lid_velocity(p) === 1.0                   # a number: the speed at every lid vertex, corners included
    lid = GBC.cavity_lid_velocity(_cavity_small(configuration="smooth"))
    @test lid(0.0, 2.0) == 0.0 && lid(1.0, 2.0) == 0.0         # zero at the corners
    @test lid(0.5, 0.0) == 0.0 && lid(0.5, 10.0) == 1.0        # at rest at t = 0, unit speed at the centre later
    @test lid(0.25, 0.1) == 16 * 0.25^2 * 0.75^2 * (1 - exp(-(0.1 / 0.25)^2))
    @test_throws ArgumentError GBC.cavity_lid_velocity(_cavity_small(configuration="ramp"))
    for configuration in ("impulsive", "smooth"), solid in (true, false)
        sim, init = GBC.build_lid_driven_cavity(_cavity_small(configuration=configuration, solid=solid); N=8)
        boundary = sim.context.numerics.scheme.boundary
        @test boundary isa ClosedDomainBoundaryData
        @test configuration == "impulsive" ? boundary.top_velocity === 1.0 : boundary.top_velocity isa Function
        @test boundary.bottom_velocity == boundary.left_velocity == boundary.right_velocity == 0.0
        @test sim.context.models.growth_source isa NoGrowth
        @test init.constraint_linf == 0.0                      # the state at rest is compatible
        @test all(==(0.0), sim.state.U) && all(==(0.0), sim.state.V)
        # At N = 8 the transition (four cells) is wider than the radius, so phi < 1.
        @test solid ? (minimum(sim.state.phi) == 0.0 && 0.5 < maximum(sim.state.phi) <= 1) : all(==(0.0), sim.state.phi)
    end
end

@testset "Lid-driven cavity: the shape of the disk" begin
    p = _cavity_small()
    sim, init = GBC.build_lid_driven_cavity(p; N=32)
    @test init.quadrature_error <= 1e-6
    shape = GBC.cavity_shape_metrics(sim.state.phi, sim.grid, sim.metrics)
    # The cell averages integrate the profile exactly (to quadrature), whose
    # area is pi r^2 + 2 pi w^2 (1/8 - 1/pi^2) for the full width w; its total
    # variation is 2 pi r, so the circularity is 1 + 2 w^2 (1/8 - 1/pi^2) / r^2.
    w = p["width_cells"] / 32
    @test abs(shape.volume - (pi * 0.2^2 + 2pi * w^2 * (1 / 8 - 1 / pi^2))) <= 1e-6
    @test hypot(shape.centroid[1] - 0.6, shape.centroid[2] - 0.5) <= 1e-3
    @test abs(shape.moment_eigenvalues[2] / shape.moment_eigenvalues[1] - 1) <= 0.02
    @test abs(shape.circularity - (1 + 2 * w^2 * (1 / 8 - 1 / pi^2) / 0.2^2)) <= 0.01
    @test abs(shape.minimum_wall_distance - (1 - 0.6 - 0.2)) <= 1 / 32
end

@testset "Lid-driven cavity: the gauge of the semi-discrete reference" begin
    sim, _ = GBC.build_lid_driven_cavity(_cavity_small(configuration="smooth"); N=8)
    ops = sim.context.scheme_operators
    W = ops.cell_volume
    @test BenchmarkUtilities._is_closed(ops)
    solve = BenchmarkUtilities._dense_pressure_solver(ops, ops.D, ops.H, W)
    x = sin.(1:length(ops.velocity_mass))
    g = ops.D * x
    pressure = solve(g, sum(W .* (abs.(ops.D) * abs.(x))))
    @test abs(sum(W .* pressure)) <= 1e-14 * maximum(abs, pressure)
    @test maximum(abs, ops.D * (ops.H * pressure) .- g) <= 1e-12 * maximum(abs, g)
    @test_throws ArgumentError solve(g .+ 1e-6, sum(W .* (abs.(ops.D) * abs.(x))))  # never absorbed by the multiplier
    # The reference stays on the constraint and in the gauge.
    z0 = GBC.semidiscrete_state(sim)
    z = GBC.semidiscrete_reference(sim.context, z0, 0.0, 0.25; substeps=64)
    @test all(==(0.0), z.U[1, :]) && all(==(0.0), z.U[end, :]) && all(==(0.0), z.V[:, 1]) && all(==(0.0), z.V[:, end])
    @test maximum(abs, divergence(z.U, z.V, sim.metrics)) <= 1e-12
    reference_pressure = GBC.semidiscrete_pressure(sim.context, z, 0.25)
    @test abs(GBC.cell_integral(reference_pressure, sim.metrics)) <= 1e-15 * maximum(abs, reference_pressure)
    @test maximum(abs, reference_pressure) > 0
    # The semi-discrete pressure is the diagnostic pressure of the scheme.
    state = GBC.semidiscrete_fsi_state(z)
    work = allocate_imex_workspace(sim.metrics)
    @test maximum(abs, diagnostic_pressure(state, 0.25, sim.context, work) .- reference_pressure) <=
          1e-10 * maximum(abs, reference_pressure)
end

@testset "Lid-driven cavity: fixed-grid temporal convergence with the smooth lid" begin
    p = _cavity_small(configuration="smooth")
    N, T = 8, 0.25
    sim0, _ = GBC.build_lid_driven_cavity(p; N=N, settings=GBC.cavity_fixed_steps(T, 8))
    z0 = GBC.semidiscrete_state(sim0)
    z = GBC.semidiscrete_reference(sim0.context, z0, 0.0, T; substeps=1024)
    zc = GBC.semidiscrete_reference(sim0.context, z0, 0.0, T; substeps=512)
    change = maximum(maximum(abs, getfield(z, f) .- getfield(zc, f)) for f in fieldnames(GBC.SemidiscreteState))
    errors = []
    for steps in (8, 16, 32, 64)
        sim, _ = GBC.build_lid_driven_cavity(p; N=N, settings=GBC.cavity_fixed_steps(T, steps))
        result = GBC.run_fixed_steps!(sim, T)
        @test result.status === :completed && result.steps == steps && result.rejections == 0
        @test result.stats["theta_max"] == 0.5                 # passive resource, no consumption
        @test result.stats["constraint"] <= 1e-11
        e = GBC.cavity_semidiscrete_errors(sim, z)
        @test abs(e.pressure_mean) <= 1e-15                    # the diagnostic pressure is mean-zero
        push!(errors, e)
    end

    # Complete state (phi, Psi, c, u), stress sigma = exp(Psi) and mean-zero
    # diagnostic pressure; measured ratios 4.24, 4.14, 4.04 (state), 3.90,
    # 3.96, 3.98 (stress), 3.66, 3.83, 3.92 (pressure), with a reference
    # change of 4e-12 against 512 substeps.
    for key in (:state, :sigma, :pressure)
        e = [getfield(x, key) for x in errors]
        ratios = e[1:end-1] ./ e[2:end]
        @test all(3.6 .<= ratios .<= 4.3)
        @test abs(ratios[end] - 4) <= 0.1
    end
    @test change <= 1e-5 * minimum(x.state for x in errors)
end

@testset "Lid-driven cavity: short runs of the elastic disk and the fluid" begin
    for (configuration, solid) in (("impulsive", true), ("smooth", true), ("impulsive", false))
        p = _cavity_small(configuration=configuration, solid=solid)
        p["N"] = 16
        sim, _ = GBC.build_lid_driven_cavity(p)
        phase0 = GBC.cell_integral(sim.state.phi, sim.metrics)
        x0 = solid ? GBC.cavity_shape_metrics(sim.state.phi, sim.grid, sim.metrics).centroid[1] : NaN
        reports = []
        status, _ = GBC.advance!(sim, 0.5; on_step=(s, r, dt) -> push!(reports, r))
        @test status === :completed && sim.controller.t == 0.5 && sim.controller.rejections == 0
        @test all(r.theta == 0.5 for r in reports)
        # Walls: no mixture or phase crosses the boundary, exactly; the
        # resource has zero diffusive flux on every wall and no consumption.
        @test all(r.ledger.mixture_outflow == (0.0, 0.0, 0.0) for r in reports)
        @test all(r.ledger.phase_outflow == (0.0, 0.0) for r in reports)
        @test all(r.ledger.growth_production == (0.0, 0.0, 0.0) for r in reports)
        @test all(r.ledger.resource_advective_outflow == (0.0, 0.0) && r.ledger.resource_diffusive_wall == (0.0, 0.0) &&
                  r.ledger.resource_diffusive_outlet == (0.0, 0.0) for r in reports)
        @test maximum(maximum(abs, r.ledger.gauge_multiplier) for r in reports) <= 1e-13
        @test maximum(max(r.constraint_linf, r.provisional_constraint_linf) for r in reports) <= 1e-11
        @test maximum(abs(r.phase_balance_defect) for r in reports) <= 1e-14
        @test maximum(abs(r.complement_balance_defect) for r in reports) <= 1e-14
        @test maximum(abs(r.resource_balance_defect) for r in reports) <= 1e-14
        @test maximum(r.mixture_balance_defect for r in reports) == 0.0
        @test all(r.minimum_phi >= 0 && r.maximum_phi <= 1 for r in reports)
        @test abs(GBC.cell_integral(sim.state.phi, sim.metrics) - phase0) <= 1e-14
        @test abs(GBC.cell_integral(sim.state.resource, sim.metrics) - 1) <= 1e-14
        cache = predictor_corrector_cache(sim.work)
        structure = GBC.structural_diagnostics(cache.psi_p, cache.psi_q, sim.state)
        @test structure.stored_non_spd_cells == 0 && structure.stored_maximum_abs_determinant_error <= 1e-10
        pressure = diagnostic_pressure(sim.state, 0.5, sim.context, sim.work)
        @test abs(GBC.cell_integral(pressure, sim.metrics)) <= 1e-15 * maximum(abs, pressure)
        @test GBC.kinetic_energy(sim.state.U, sim.state.V, sim.context) > 0
        if solid
            shape = GBC.cavity_shape_metrics(sim.state.phi, sim.grid, sim.metrics)
            @test shape.volume ≈ GBC.cell_integral(sim.state.phi, sim.metrics) rtol = 1e-14
            @test shape.centroid[1] < x0                       # carried by the clockwise circulation
        else
            @test all(==(0.0), sim.state.phi)
            @test all(isnan, GBC.cavity_shape_metrics(sim.state.phi, sim.grid, sim.metrics).centroid)
        end
        row = GBC.cavity_series_row(sim, Dict{String,Float64}())
        @test Set(keys(row)) == Set(GBC.CAVITY_SERIES_COLUMNS)
    end
end

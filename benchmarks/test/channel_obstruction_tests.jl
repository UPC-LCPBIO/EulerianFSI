using Test
using LinearAlgebra
using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators

# Two colonies growing in a channel driven by a pressure difference or by a
# prescribed inflow: parameters and boundary data, the colony geometry and
# its signed distance, the initialization (symmetry, empty ends, compatible
# projection), the diagnostics and stop rules, the brackets of obstruction
# levels, short runs with their ledgers, and continuation from a checkpoint.

const GBX = ChannelObstructionBenchmark

_channel(; configuration="growing", Ny=8, drive="pressure") =
    (p = GBX.channel_obstruction_parameters(); p["configuration"] = configuration; p["Ny"] = Ny; p["drive"] = drive; p)

@testset "Channel obstruction: parameters, drive and boundary data" begin
    p = _channel()
    @test p["drive"] == "pressure" && p["Lx"] == 4.0
    @test p["inlet_pressure"] - p["outlet_pressure"] ≈ 12 * p["Lx"] / p["Re"]     # empty-channel Poiseuille drop
    @test [GBX.channel_obstruction_growth_rate(_channel(configuration=c)) for c in ("empty", "control", "growing")] ==
          [0.0, 0.0, 0.1]
    @test_throws ArgumentError GBX.channel_obstruction_growth_rate(_channel(configuration="closing"))
    q = _channel()
    q["drive"] = "flux"
    @test_throws ArgumentError GBX.channel_obstruction_boundary(q)
    boundary = GBX.channel_obstruction_boundary(p)
    @test boundary.left_opening.intervals == [(0.0, 1.0)] && boundary.right_opening.intervals == [(0.0, 1.0)]
    @test boundary.left_opening.pressure == 2.4 && boundary.right_opening.pressure == 0.0
    @test boundary.left_opening.resource_inflow == 1.0 && boundary.right_opening.resource_inflow == 1.0
    @test boundary.left_opening.phi_inflow == 0.0 && boundary.right_opening.phi_inflow == 0.0
    @test boundary.resource_left === Dirichlet(1.0) && boundary.resource_right === Neumann(0.0)
    @test boundary.bottom_opening === nothing && boundary.top_opening === nothing
    sim, _ = GBX.build_channel_obstruction(p)
    ops = sim.context.scheme_operators
    @test (sim.metrics.Nx, sim.metrics.Ny) == (32, 8)
    @test sort(unique(ops.pressure_side)) == [:left, :right] && length(ops.pressure_faces) == 16
    @test sim.context.models.phase_field_method.alpha == 8
    # The velocity drive: an inlet with the steady parabolic inflow of mean
    # inlet_mean_velocity at x = 0, the same outlet at x = Lx.
    v = _channel(drive="velocity")
    v["inlet_mean_velocity"] = 0.5
    boundary = GBX.channel_obstruction_boundary(v)
    @test boundary.left_opening isa BoundaryInlet && boundary.left_opening.intervals == [(0.0, 1.0)]
    @test boundary.left_opening.velocity(0.5, 3.0) == 0.75 && boundary.left_opening.acceleration == 0.0
    @test boundary.left_opening.resource_inflow == 1.0 && boundary.left_opening.phi_inflow == 0.0
    @test boundary.right_opening.pressure == 0.0 && boundary.resource_left === Dirichlet(1.0)
    sim, _ = GBX.build_channel_obstruction(v)
    ops = sim.context.scheme_operators
    @test all(==(:inlet), ops.geometry.left) && all(==(:pressure), ops.geometry.right)
    @test length(ops.pressure_faces) == 8
end

@testset "Channel obstruction: colony profile and signed distance" begin
    p = _channel()
    H(x) = GBX.channel_colony_height(p, x)
    @test H(2.0) == 0.15 && H(1.0) < 1e-17 && H(3.0) < 1e-17 && H(0.5) == 0 && H(3.5) == 0
    @test H(1.5) ≈ 0.075
    d(x, y) = GBX.channel_colony_signed_distance(p, x, y)
    # At the crest the nearest point is the crest (radius of curvature 1.35).
    @test d(2.0, 0.1) ≈ 0.05 atol=1e-12
    @test d(2.0, 0.2) ≈ -0.05 atol=1e-12
    @test d(2.0, 0.9) ≈ 0.05 atol=1e-12                     # the top colony, by symmetry
    # Against a brute-force minimization over the curve.
    brute(x, y) = (s = range(1.0, 3.0; length=200001);
                   min(minimum(hypot.(s .- x, H.(s) .- y)), minimum(hypot.(s .- x, (1 .- H.(s)) .- y))))
    for (x, y) in ((1.3, 0.02), (1.7, 0.12), (2.4, 0.05), (0.95, 0.01), (3.05, 0.03), (2.2, 0.93), (1.1, 0.99))
        @test abs(abs(d(x, y)) - brute(x, y)) <= 1e-8
        @test (d(x, y) > 0) == (y < H(x) || y > 1 - H(x))
    end
    # The walls are not interfaces: no layer where H = 0, and the band
    # version has the right sign and magnitude at least the band elsewhere.
    @test d(0.5, 0.0) <= -0.5 && d(3.5, 1.0) <= -0.5
    for (x, y) in ((0.2, 0.0), (2.0, 0.5), (2.0, 0.0), (1.5, 1.0))
        db = GBX.channel_colony_signed_distance(p, x, y; band=0.05)
        @test sign(db) == sign(d(x, y))
        @test abs(db) >= 0.05 || abs(db - d(x, y)) <= 1e-12
    end
end

@testset "Channel obstruction: initialization" begin
    for drive in ("pressure", "velocity"), configuration in ("empty", "control", "growing")
        p = _channel(configuration=configuration, Ny=16, drive=drive)
        sim, init = GBX.build_channel_obstruction(p)
        @test init.constraint_linf <= 1e-11
        # Discrete divergence theorem: Q_out - Q_in = <G>.
        @test abs(init.outflow - init.inflow - init.growth_integral) <= 1e-13
        flux = classified_boundary_velocity_flux(sim.context.scheme_operators, sim.state.U, sim.state.V)
        @test flux.bottom == 0 && flux.top == 0
        @test all(==(0.0), sim.state.V[:, 1]) && all(==(0.0), sim.state.V[:, end])
        @test init.end_phi == 0                                  # no material at the open ends
        @test init.symmetry_defect <= 1e-15
        if configuration == "empty"
            @test all(==(0.0), sim.state.phi) && isnan(init.gap)
            # The face means of 6 y (1 - y) carry the flux 1 exactly; with
            # D u = 0 the projection does not change them.
            @test abs(init.inflow - 1) <= 1e-13 && init.projection_change_mass_norm <= 1e-12
        else
            @test init.quadrature_error <= 1e-6
            @test abs(init.gap - 0.70) <= 0.01                   # the sharp gap 1 - 2 * 0.15
            @test abs(init.minimum_area - 0.70) <= 0.01
            @test maximum(sim.state.phi) > 0.95 && minimum(sim.state.phi) == 0
            @test configuration == "control" ? init.growth_integral == 0 : init.growth_integral > 0
        end
        # With the velocity drive the inlet carries the face means of
        # 6 y (1 - y), whose flux is 1 exactly, whatever the growth.
        if drive == "velocity"
            @test maximum(abs, sim.state.U[1, :] .- [6 * (y * (1 - y) - (1 / 16)^2 / 12) for y in sim.grid.y_p]) <= 1e-14
            @test abs(init.inflow - 1) <= 1e-14
        end
    end
end

@testset "Channel obstruction: diagnostics, stop rules and obstruction brackets" begin
    p = _channel(configuration="control", Ny=8)
    sim, init = GBX.build_channel_obstruction(p)
    h = 1 / 8
    # A synthetic indicator: in column 5, phi = 1, 1, 0.6, 0.2, 0, 0, 0.4, 1
    # from bottom to top (cell centres y_j = (j - 1/2) h). The crossings are
    # interpolated linearly between cell centres along the column: 1/2 at
    # y = 2.75h (bottom) and 7.5h - h/1.2 (top); 0.95 and 0.05 at 1.625h and
    # 4.25h (bottom), 7.5h - h/12 and 5.625h (top).
    sim.state.phi .= 0
    sim.state.phi[5, :] .= [1.0, 1.0, 0.6, 0.2, 0.0, 0.0, 0.4, 1.0]
    m = GBX.channel_obstruction_metrics(sim)
    @test m.gap ≈ (7.5 - 1 / 1.2 - 2.75) * h
    @test m.gap_x == sim.grid.x_p[5] && !m.merged
    @test m.minimum_area ≈ (8 - 4.2) * h && m.minimum_area_x == sim.grid.x_p[5]
    @test m.transition_width ≈ max((4.25 - 1.625) * h, (7.5 - 1 / 12 - 5.625) * h)
    # Stop rules with a sharp column: 1/2 crossings at 3h and 7h (gap 4h =
    # 0.5), transition widths 0.9h. Unresolved when the gap is below
    # max(resolution_cells h, 2 w_initial, 2 w_measured).
    sim.state.phi[5, :] .= [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    @test GBX.channel_obstruction_metrics(sim).gap ≈ 0.5
    @test GBX.channel_obstruction_metrics(sim).transition_width ≈ 0.9h
    p["resolution_cells"] = 2.0
    @test GBX.channel_obstruction_stop(sim, 0.0) === nothing
    @test occursin("unresolved gap", GBX.channel_obstruction_stop(sim, 0.3))      # 2 w_initial = 0.6
    p["resolution_cells"] = 8.0
    @test occursin("unresolved gap", GBX.channel_obstruction_stop(sim, 0.0))      # 8h = 1
    p["resolution_cells"] = 2.0
    sim.state.phi[5, 4:7] .= 0.7                                                  # merged column
    @test GBX.channel_obstruction_metrics(sim).merged
    @test occursin("merged", GBX.channel_obstruction_stop(sim, 0.0))
    sim.state.phi .= 0
    sim.state.phi[32, 3] = 0.06
    @test occursin("open end", GBX.channel_obstruction_stop(sim, 0.0))
    # With the protocol's resolution_cells = 8, the colonies of height 0.15
    # are not resolved on 32 x 8 cells: the gap rule holds already at t = 0.
    q = _channel(configuration="control", Ny=8)
    coarse, coarse_init = GBX.build_channel_obstruction(q)
    @test occursin("unresolved gap", GBX.channel_obstruction_stop(coarse, coarse_init.transition_width))
    # Brackets of the obstruction levels reached, with interpolated times.
    events = GBX.obstruction_event_brackets([0.0, 1.0, 2.0, 3.0], [0.0, 0.2, 0.6, 0.8], [0.25, 0.5, 0.75, 0.9])
    @test [e["level"] for e in events] == [0.25, 0.5, 0.75]
    @test events[1]["t_before"] == 1.0 && events[1]["t_after"] == 2.0 && events[1]["t_interpolated"] ≈ 1.125
    @test events[3]["t_interpolated"] ≈ 2.75
end

@testset "Channel obstruction: short run, ledgers and continuation from a checkpoint" begin
    p = _channel(configuration="growing", Ny=16)
    sim, init = GBX.build_channel_obstruction(p)
    reports = []
    status, _ = GBX.advance!(sim, 0.1; on_step=(s, r, dt) -> push!(reports, r),
                             stop=(s, r) -> GBX.channel_obstruction_stop(s, init.transition_width))
    @test status === :completed && sim.controller.t == 0.1
    @test !isempty(reports)
    for r in reports
        for j in 1:3
            @test abs(r.ledger.mixture_outflow[j] - r.ledger.growth_production[j]) <= 1e-13
        end
        @test max(r.constraint_linf, r.provisional_constraint_linf) <= 1e-10
        @test abs(r.phase_balance_defect) <= 1e-14 && abs(r.resource_balance_defect) <= 1e-14
        @test r.minimum_phi >= 0 && r.maximum_phi <= 1 && r.minimum_resource >= 0 && r.non_spd_cells == 0
        @test r.ledger.resource_diffusive_wall == (0.0, 0.0)          # the Dirichlet side is the inlet
    end
    m = GBX.channel_obstruction_metrics(sim)
    @test m.outflow > m.inflow > 0 && m.inlet_backflow_faces == 0
    @test m.section_fluxes[1] < m.section_fluxes[2] < m.section_fluxes[3]   # growth between the sections
    row = GBX.channel_obstruction_series_row(sim, Dict{String,Float64}(), init.minimum_area)
    @test Set(keys(row)) == Set(GBX.CHANNEL_OBSTRUCTION_SERIES_COLUMNS)
    # The reduction is defined against the initial minimum; over this short
    # interval it may have either sign (the diffuse profile adjusts as the
    # colonies grow), so only the definition and the ledger are checked.
    @test row["reduction"] == 1 - m.minimum_area / init.minimum_area
    @test abs(sim.ledger["phase_change"] - (sim.ledger["phase_production"] - sim.ledger["phase_outflow"])) <= 1e-14
    @test sim.ledger["phase_production"] > 0 && abs(sim.ledger["phase_outflow"]) <= 1e-12
    @test abs(row["outflow"] - row["inflow"] - row["growth_integral"]) <= 1e-13
    # Continuation from a checkpoint is bitwise identical to the run without
    # interruption.
    directory = mktempdir()
    a, _ = GBX.build_channel_obstruction(p)
    GBX.advance!(a, 0.05)
    path = GBX.save_checkpoint(directory, a; label="t0.05")
    GBX.advance!(a, 0.1)
    b, _ = GBX.build_channel_obstruction(p)
    GBX.load_checkpoint!(b, path)
    GBX.advance!(b, 0.1)
    @test all(isequal(getfield(a.state, f), getfield(b.state, f)) for f in fieldnames(FSIState))
    @test a.controller.steps == b.controller.steps && a.ledger == b.ledger
end

@testset "Channel obstruction: a short run with the velocity drive" begin
    # The inflow stays the prescribed one while the colonies grow; the
    # outflow exceeds it by the integrated growth, and the pressure drop is
    # whatever the colonies require. By the discrete divergence theorem the
    # mixture outflow of a stage differs from its production by
    # <1, D u + D_P b - G>_W, at most |Omega| times the constraint residual of
    # the stage velocity (the incoming, provisional and new velocity); one
    # step of this run has a provisional residual of 4.7e-11. That tolerance
    # depends on the residual, so the accuracy of the linear solves is
    # assessed separately: the residual of every accepted velocity is
    # recomputed from the committed state with the public operators, and it
    # is bounded absolutely and relative to the cellwise scale
    # sum_f |D_Kf| |u_f| + |G_K| of the terms it cancels.
    p = _channel(configuration="growing", Ny=16, drive="velocity")
    sim, init = GBX.build_channel_obstruction(p)
    inlet = copy(sim.state.U[1, :])
    ops = sim.context.scheme_operators
    reports, solves = [], []
    function record(s, r, dt)
        push!(reports, r)
        u = classified_velocity_vector(ops, s.state.U, s.state.V)
        b = classified_prescribed_velocity(ops, s.state.U, s.state.V)
        G = zeros(size(s.state.phi))
        GBX.growth_source!(G, s.context.models.growth_source, s.state.phi, s.state.resource)
        residual = ops.D * u .+ ops.D_prescribed * b .- vec(G)
        scale = abs.(ops.D) * abs.(u) .+ abs.(ops.D_prescribed) * abs.(b) .+ abs.(vec(G))
        push!(solves, (absolute=maximum(abs, residual), scaled=maximum(abs.(residual) ./ scale),
                       reported=r.constraint_linf))
    end
    status, _ = GBX.advance!(sim, 0.1; on_step=record,
                             stop=(s, r) -> GBX.channel_obstruction_stop(s, init.transition_width))
    @test status === :completed && sim.controller.t == 0.1 && !isempty(reports)
    @test sim.state.U[1, :] == inlet
    for solve in solves
        @test solve.absolute <= 1e-10 && solve.scaled <= 1e-11
        @test abs(solve.absolute - solve.reported) <= 1e-14
    end
    area = 4.0
    incoming = init.constraint_linf
    for r in reports
        residuals = (incoming, r.provisional_constraint_linf, r.constraint_linf)
        @test all(j -> abs(r.ledger.mixture_outflow[j] - r.ledger.growth_production[j]) <= 1e-14 + area * residuals[j], 1:3)
        @test max(r.constraint_linf, r.provisional_constraint_linf) <= 1e-10
        incoming = r.constraint_linf
        @test abs(r.phase_balance_defect) <= 1e-14 && abs(r.resource_balance_defect) <= 1e-14
        @test r.minimum_phi >= 0 && r.maximum_phi <= 1 && r.minimum_resource >= 0 && r.non_spd_cells == 0
    end
    m = GBX.channel_obstruction_metrics(sim)
    @test abs(m.inflow - 1) <= 1e-14 && m.outflow > m.inflow && m.inlet_backflow_faces == 0
    row = GBX.channel_obstruction_series_row(sim, Dict{String,Float64}(), init.minimum_area)
    @test abs(row["outflow"] - row["inflow"] - row["growth_integral"]) <= 1e-13
    pressure = diagnostic_pressure(sim.state, sim.controller.t, sim.context, sim.work)
    @test all(isfinite, pressure)
    @test sum(pressure[1, :]) > sum(pressure[end, :])                         # a drop towards the outlet
end

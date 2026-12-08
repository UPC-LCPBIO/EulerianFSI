using Test
using LinearAlgebra
using EulerianFSI
using EulerianFSI.LogStructureTensor

# Read-only interface of StructurePreservingPredictorCorrector: the ledger of
# the step report, the semi-discrete tendencies and the transfer of the
# workspace cache used for checkpoints.

function _interface_fixture(N; diffusivity=0.06, dt_scale=1.0, source=0.0, consumption=0.7, c_scale=1.0)
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
    sigma_in = sigma_from_psi(0.04, -0.03)
    boundary = OpenChannelBoundaryData(
        phi_inflow=0.25,
        sigma_inflow=(xx=sigma_in[1], yy=sigma_in[2], xy=sigma_in[3]),
        resource_inflow=0.8,
        resource_wall=Dirichlet(0.3),
        resource_outlet=Dirichlet((x, t) -> 0.6 + 0.1 * t),
        outlet_pressure=(x, t) -> 0.05 * sin(2pi * x) + 0.4 * t,
        resource_source=source,
    )
    models = FSIModels(
        growth_source=SaturatingResourceGrowth(1.0, 1.0),
        resource_consumption=SaturatingResourceConsumption(consumption, 1.0),
        viscosity=HarmonicPhaseViscosity(0.04, 0.08),
        diffusivity=HarmonicPhaseDiffusivity(diffusivity, 0.5 * diffusivity),
        elastic_stress=LinearInternalTensorStress(1.0),
        phase_field_method=PirozzoliUWCDIPhaseField(N; delta_normal=0.01),
    )
    numerics = IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary))
    context = build_imex_context(metrics, models; numerics=numerics)
    work = allocate_imex_workspace(metrics)
    phi = [0.5 * (1 + tanh((0.3 - hypot(x - 0.5, y - 0.2)) / 0.08)) for x in grid.x_p, y in grid.y_p]
    c = [c_scale * (0.5 + 0.3 * cos(2pi * x) * y) for x in grid.x_p, y in grid.y_p]
    p = [0.05 * sin(2pi * x) * y for x in grid.x_p, y in grid.y_p]
    q = [0.04 * cos(2pi * y) for x in grid.x_p, y in grid.y_p]
    sxx, syy, sxy = zeros(N, N), zeros(N, N), zeros(N, N)
    sigma_from_psi!(sxx, syy, sxy, p, q)
    U = [0.1 * sin(2pi * (i - 1) / N) for i in 1:(N + 1), j in 1:N]
    U[end, :] .= U[1, :]
    V = zeros(N, N + 1)
    state = FSIState(U, V, phi, c, sxx, syy, sxy)
    make_velocity_compatible!(state, context, work)
    return metrics, context, work, state
end

_snapshot(s::FSIState) = deepcopy(s)

@testset "Predictor-corrector: the ledger recomposes every balance" begin
    for (diffusivity, expect_stiff) in ((0.06, false), (5.0, true))
        metrics, context, work, state = _interface_fixture(8; diffusivity=diffusivity)
        t = 0.0
        for step in 1:4
            report = integrate_step!(state, t, 0.01, context, work)
            L = report.ledger
            @test L.dt == 0.01
            @test (report.theta > 0.5) == expect_stiff
            @test L.weights[2] == report.theta && abs(L.weights[1] + L.weights[2] - 1) <= 4eps()
            scale = 1.0
            phase = L.phase_integral[2] - L.phase_integral[1] -
                    L.dt / 2 * sum(L.phase_production[j] - L.phase_outflow[j] for j in 1:2)
            @test abs(phase - report.phase_balance_defect) <= 1e-14 * scale
            complement = ((1.0 - L.phase_integral[2]) - (1.0 - L.phase_integral[1])) -
                         L.dt / 2 * sum((L.growth_production[j] - L.phase_production[j]) -
                                        (L.mixture_outflow[j] - L.phase_outflow[j]) for j in 1:2)
            @test abs(complement - report.complement_balance_defect) <= 1e-14 * scale
            mixture = maximum(abs(L.mixture_outflow[j] - L.growth_production[j]) for j in 1:3)
            @test mixture == report.mixture_balance_defect
            resource = L.resource_integral[2] - L.resource_integral[1] - L.dt * sum(
                L.weights[j] * (L.resource_source[j] - L.consumption[j] - L.resource_advective_outflow[j] -
                                L.resource_diffusive_wall[j] - L.resource_diffusive_outlet[j]) for j in 1:2)
            @test abs(resource - report.resource_balance_defect) <= 1e-14 * scale
            # The balances themselves close to rounding.
            @test abs(report.phase_balance_defect) <= 1e-13
            @test abs(report.resource_balance_defect) <= 1e-13
            @test L.resource_source == (0.0, 0.0)
            t += 0.01
        end
    end
end

@testset "Predictor-corrector: the exposed tendencies drive the step" begin
    metrics, context, work, state = _interface_fixture(8)
    cache = predictor_corrector_cache(work)
    @test !cache.psi_valid
    psi = zeros(8, 8), zeros(8, 8)
    for k in eachindex(psi[1])
        psi[1][k], psi[2][k] = psi_from_sigma(state.sigma_xx[k], state.sigma_yy[k], state.sigma_xy[k])
    end
    before = _snapshot(state)
    F = predictor_corrector_tendencies(state.phi, psi[1], psi[2], state.resource, state.U, state.V, 0.0, context)
    @test state.phi == before.phi && state.U == before.U        # arguments are not modified
    @test maximum(abs, F.D * F.u .- vec(F.G)) <= 1e-12            # compatible state
    @test size(F.A) == (64, 64) && length(F.s) == 64 && length(F.E) == length(F.u)
    @test all(>(0), F.velocity_mass) && all(>(0), F.cell_volume)
    # One step differs from the forward-Euler update with these tendencies by
    # O(dt^2) in every material and resource component.
    defects = Float64[]
    for dt in (2e-3, 1e-3, 5e-4)
        s = _snapshot(state)
        w = allocate_imex_workspace(metrics)
        integrate_step!(s, 0.0, dt, context, w)
        c_euler = (F.cell_volume .* vec(state.resource) .+ dt .* (F.A * (F.cell_volume .* vec(state.resource)) .+ F.s)) ./ F.cell_volume
        push!(defects, max(
            maximum(abs, s.phi .- (state.phi .+ dt .* F.R)),
            maximum(abs, vec(s.resource) .- c_euler),
        ))
    end
    ratios = defects[1:2] ./ defects[2:3]
    @test all(3.5 .< ratios .< 4.5)
    # The wrong scheme is refused.
    grid = generate_grid(1.0, 1.0, 4, 4; stretch_x=:uniform, stretch_y=:uniform)
    other = build_mesh_metrics(grid; periodic_x=true, periodic_y=true)
    px = BoundaryConditionSetup(Periodic(), Periodic(), Periodic(), Periodic())
    bcs = FSIBoundaryConditions(px, px, px, px, px, (xx=px, yy=px, xy=px))
    legacy = build_imex_context(other, bcs, FSIModels(); use_projection_amg=false)
    @test_throws ArgumentError predictor_corrector_tendencies(zeros(4, 4), zeros(4, 4), zeros(4, 4), zeros(4, 4),
                                                             zeros(5, 4), zeros(4, 5), 0.0, legacy)
end

@testset "Predictor-corrector: a restored cache continues the trajectory bitwise" begin
    metrics, context, work, state = _interface_fixture(8)
    t = 0.0
    for _ in 1:3
        integrate_step!(state, t, 0.01, context, work)
        t += 0.01
    end
    saved_state = _snapshot(state)
    saved_cache = predictor_corrector_cache(work)
    @test saved_cache.psi_valid

    reports_a = PredictorCorrectorStepReport[]
    ta = t
    for _ in 1:3
        push!(reports_a, integrate_step!(state, ta, 0.01, context, work))
        ta += 0.01
    end

    restarted = _snapshot(saved_state)
    fresh = allocate_imex_workspace(metrics)
    restore_predictor_corrector_cache!(fresh, saved_cache)
    tb = t
    reports_b = PredictorCorrectorStepReport[]
    for _ in 1:3
        push!(reports_b, integrate_step!(restarted, tb, 0.01, context, fresh))
        tb += 0.01
    end
    for name in fieldnames(FSIState)
        @test isequal(getfield(state, name), getfield(restarted, name))
    end
    @test all(!r.psi_reconstructed for r in reports_b)
    for (a, b) in zip(reports_a, reports_b)
        for name in fieldnames(PredictorCorrectorStepReport)
            @test isequal(getfield(a, name), getfield(b, name))
        end
    end
    @test isequal(predictor_corrector_cache(work).psi_p, predictor_corrector_cache(fresh).psi_p)

    # Inconsistent caches are refused and leave the workspace unchanged.
    target = allocate_imex_workspace(metrics)
    untouched = predictor_corrector_cache(target)
    bad_sigma = merge(saved_cache, (sigma_xx = saved_cache.sigma_xx .* (1 + 4eps()),))
    @test_throws ArgumentError restore_predictor_corrector_cache!(target, bad_sigma)
    bad_phi = merge(saved_cache, (phi = saved_cache.phi .+ 1e-6,))
    bad_phi.phi[1] = 1.0 + 1e-6
    @test_throws ArgumentError restore_predictor_corrector_cache!(target, bad_phi)
    bad_size = merge(saved_cache, (psi_p = zeros(4, 4),))
    @test_throws ArgumentError restore_predictor_corrector_cache!(target, bad_size)
    @test isequal(predictor_corrector_cache(target), untouched)
    # Restoring an empty cache resets the workspace.
    restore_predictor_corrector_cache!(work, untouched)
    @test !predictor_corrector_cache(work).psi_valid
end

@testset "Predictor-corrector: non-negative resource source" begin
    N = 8
    # The zero source adds nothing: omitted, zero and an explicit zero matrix
    # give bitwise identical steps.
    finals = map((0.0, zeros(N, N), (x, y, t) -> 0.0)) do source
        metrics, context, work, state = _interface_fixture(N; source=source)
        reports = [integrate_step!(state, 0.01 * (k - 1), 0.01, context, work) for k in 1:3]
        @test all(r.ledger.resource_source == (0.0, 0.0) for r in reports)
        state
    end
    for name in fieldnames(FSIState)
        @test isequal(getfield(finals[1], name), getfield(finals[2], name))
        @test isequal(getfield(finals[1], name), getfield(finals[3], name))
    end

    # The source is evaluated at t^n and t^{n+1} and enters the balance with
    # the weights of the step, in the non-stiff and the stiff regime.
    source(x, y, t) = 0.3 + 0.2 * sin(2pi * x) * y + 0.5 * t
    for (diffusivity, stiff) in ((0.06, false), (5.0, true))
        metrics, context, work, state = _interface_fixture(N; diffusivity=diffusivity, source=source)
        reference = deepcopy(state)
        _, context0, work0, _ = _interface_fixture(N; diffusivity=diffusivity)
        t = 0.2
        report = integrate_step!(state, t, 0.01, context, work)
        report0 = integrate_step!(reference, t, 0.01, context0, work0)
        @test (report.theta > 0.5) == stiff
        L = report.ledger
        cell = 1 / N^2
        exact(tk) = sum(source((i - 0.5) / N, (j - 0.5) / N, tk) * cell for i in 1:N, j in 1:N)
        @test L.resource_source[1] ≈ exact(t) rtol=1e-14
        @test L.resource_source[2] ≈ exact(t + 0.01) rtol=1e-14
        @test abs(report.resource_balance_defect) <= 1e-14
        w = L.weights
        change = L.resource_integral[2] - L.resource_integral[1]
        flux = sum(w[j] * (L.resource_source[j] - L.consumption[j] - L.resource_advective_outflow[j] -
                           L.resource_diffusive_wall[j] - L.resource_diffusive_outlet[j]) for j in 1:2)
        @test abs(change - L.dt * flux) <= 1e-14
        # A non-negative source only adds resource.
        @test L.resource_integral[2] > report0.ledger.resource_integral[2]
    end

    # A callable t -> matrix supplies cell values (e.g. exact cell means); it
    # is called at the stage times of the step.
    times = Float64[]
    cells(t) = (push!(times, t); fill(0.4, N, N))
    metrics, context, work, state = _interface_fixture(N; source=cells)
    integrate_step!(state, 0.3, 0.05, context, work)
    @test sort(unique(times)) == [0.3, 0.35]

    # Positivity under a stiff weight with strong consumption and a small resource.
    metrics, context, work, state = _interface_fixture(N; diffusivity=5.0, consumption=40.0, c_scale=1e-3,
                                                     source=(x, y, t) -> 1e-3 * (1 + sin(2pi * x)))
    for k in 1:5
        report = integrate_step!(state, 0.01 * (k - 1), 0.01, context, work)
        @test report.theta > 0.5
        @test report.minimum_resource >= 0 && report.minimum_provisional_resource >= 0
        @test abs(report.resource_balance_defect) <= 1e-15
    end

    # Negative, non-finite or misshaped sources are refused, never clipped;
    # a refused evaluation leaves the state unchanged.
    @test_throws ArgumentError OpenChannelBoundaryData(resource_source=-0.1)
    @test_throws ArgumentError OpenChannelBoundaryData(resource_source=fill(NaN, 2, 2))
    @test_throws ArgumentError OpenChannelBoundaryData(resource_source="1")
    metrics, context, work, state = _interface_fixture(N; source=(x, y, t) -> t > 0.005 ? -1e-3 : 0.1)
    before = deepcopy(state)
    @test_throws ArgumentError integrate_step!(state, 0.0, 0.01, context, work)
    @test all(isequal(getfield(before, f), getfield(state, f)) for f in fieldnames(FSIState))
    metrics, context, work, state = _interface_fixture(N; source=ones(N - 1, N))
    @test_throws DimensionMismatch integrate_step!(state, 0.0, 0.01, context, work)
end

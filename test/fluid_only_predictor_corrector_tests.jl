using Test
using EulerianFSI
using EulerianFSI.LogStructureTensor

# The fluid-only configuration of the predictor-corrector (`fluid_only =
# true`): its gate, the refusal of every departure from phi = 0, phi_in = 0,
# sigma = I and vanishing growth and consumption, and its equivalence with the
# complete scheme. Under these conditions the indicator, resource and
# velocity of the two schemes agree bitwise up to the signs of exact zeros,
# step by step and through rejections, on the open channel with the
# Kolmogorov force, a closed cavity with a lid, an open cavity with backflow
# through its aperture and a channel with a time-dependent inlet, while the
# complete scheme carries a passive logarithm that the fluid-only scheme does
# not compute. The workspace transfer restarts a fluid-only run bitwise, and
# a solid inserted with B = I after either precursor continues identically.

function _fo_metrics(Lx, Ly, Nx, Ny; periodic_x=false)
    grid = generate_grid(Lx, Ly, Nx, Ny; stretch_x=:uniform, stretch_y=:uniform)
    return grid, build_mesh_metrics(grid; periodic_x=periodic_x, periodic_y=false)
end

_fo_models(h; body_force=NoBodyForce(), viscosity=HarmonicPhaseViscosity(0.05, 0.2)) =
    FSIModels(growth_source=SaturatingResourceGrowth(0.2, 1.0), viscosity=viscosity,
              diffusivity=HarmonicPhaseDiffusivity(0.05, 0.025),
              resource_consumption=SaturatingResourceConsumption(0.3, 1.0),
              elastic_stress=LinearInternalTensorStress(0.5),
              phase_field_method=PirozzoliUWCDIPhaseField(1 / h; delta_normal=0.01), body_force=body_force)

_fo_context(metrics, models, boundary; fluid_only, cfl_max=1.0) =
    build_imex_context(metrics, models; numerics=IMEXNumerics(scheme=StructurePreservingPredictorCorrector(
        boundary=boundary, cfl_max=cfl_max, fluid_only=fluid_only)))

# A fluid state: phi = 0, B = I, a resource and a velocity guess (made
# compatible by make_velocity_compatible!).
function _fo_state(grid; swirl=0.3, flow=0.0)
    Nx, Ny = length(grid.x_p), length(grid.y_p)
    Lx = grid.x_u[end]
    c = [1.0 + 0.3 * cos(2pi * x / Lx) * y for x in grid.x_p, y in grid.y_p]
    U = [swirl * sin(2pi * x / Lx) * cos(pi * y) + flow * 4 * y * (1 - y) for x in grid.x_u, y in grid.y_p]
    V = [-swirl * cos(2pi * x / Lx) * sin(pi * y) for x in grid.x_p, y in grid.y_v]
    return FSIState(U, V, zeros(Nx, Ny), c, ones(Nx, Ny), ones(Nx, Ny), zeros(Nx, Ny))
end

_fo_copy(s::FSIState) = FSIState(copy(s.U), copy(s.V), copy(s.phi), copy(s.resource),
                                 copy(s.sigma_xx), copy(s.sigma_yy), copy(s.sigma_xy))

function _fo_refused(f)
    try
        f()
        return false
    catch e
        return e isa ArgumentError && occursin("fluid_only", e.msg)
    end
end

# The report entries that describe the log tensor: r_max and the
# diagnostics of the stored components of exp(Psi).
const _FO_PSI_FIELDS = (:maximum_log_tensor_norm, :minimum_sigma_eigenvalue, :maximum_abs_sigma_determinant_error,
                        :non_spd_cells)

# The four configurations of the equivalence test.
function _fo_configuration(name::Symbol)
    lid = (x, t) -> 2 * 16 * x^2 * (1 - x)^2 * (1 - exp(-(t / 0.1)^2))
    if name === :channel
        grid, metrics = _fo_metrics(1.0, 1.0, 12, 12; periodic_x=true)
        boundary = OpenChannelBoundaryData(resource_inflow=1.0, resource_outlet=Dirichlet(1.0))
        models = _fo_models(1 / 12; body_force=KolmogorovBodyForce(1.0, 2pi), viscosity=ConstantViscosity(0.02))
        return grid, metrics, models, boundary, _fo_state(grid), 0.0
    elseif name === :closed_cavity
        grid, metrics = _fo_metrics(1.0, 1.0, 8, 8)
        boundary = ClosedDomainBoundaryData(top_velocity=lid, resource_top=Dirichlet(1.0))
        state = _fo_state(grid)
        state.U[1, :] .= 0.0
        state.U[end, :] .= 0.0
        state.V[:, end] .= 0.0
        state.V[:, 1] .= 0.0
        models = FSIModels(growth_source=NoGrowth(), viscosity=HarmonicPhaseViscosity(0.05, 0.2),
                           diffusivity=HarmonicPhaseDiffusivity(0.05, 0.025),
                           resource_consumption=SaturatingResourceConsumption(0.3, 1.0),
                           elastic_stress=LinearInternalTensorStress(0.5),
                           phase_field_method=PirozzoliUWCDIPhaseField(8; delta_normal=0.01))
        return grid, metrics, models, boundary, state, 0.0
    elseif name === :open_cavity
        grid, metrics = _fo_metrics(1.0, 1.0, 8, 8)
        boundary = PartiallyOpenBoundaryData(
            bottom_opening=BoundaryOpening((0.25, 0.625); pressure=(x, t) -> 0.2 * sin(2pi * x) + t,
                                           resource_inflow=0.5),
            top_velocity=lid, resource_top=Dirichlet(1.0), resource_bottom=Dirichlet(0.3))
        state = _fo_state(grid)
        state.U[1, :] .= 0.0
        state.U[end, :] .= 0.0
        state.V[:, end] .= 0.0
        state.V[:, 1] .= 0.0
        return grid, metrics, _fo_models(1 / 8), boundary, state, 0.0
    elseif name === :inlet_channel
        grid, metrics = _fo_metrics(4.0, 1.0, 16, 4)
        boundary = PartiallyOpenBoundaryData(
            left_opening=BoundaryInlet((0.0, 1.0); velocity=(y, t) -> 4 * y * (1 - y) * (1 + 0.5 * sin(5t)),
                                       acceleration=(y, t) -> 4 * y * (1 - y) * 2.5 * cos(5t), resource_inflow=1.0),
            right_opening=BoundaryOpening((0.0, 1.0); pressure=0.0, resource_inflow=1.0),
            resource_left=Dirichlet(1.0))
        return grid, metrics, _fo_models(1 / 4), boundary, _fo_state(grid; swirl=0.0, flow=1.0), 0.1
    end
    throw(ArgumentError("unknown configuration $name"))
end

@testset "Fluid-only configuration: gate and refusals" begin
    @test StructurePreservingPredictorCorrector().fluid_only == false
    @test StructurePreservingPredictorCorrector(fluid_only=true).fluid_only == true
    N = 6
    grid, metrics = _fo_metrics(1.0, 1.0, N, N; periodic_x=true)
    models = _fo_models(1 / N)
    # No solid may enter through a boundary: static inflow indicators are
    # checked when the context is built.
    @test _fo_refused(() -> _fo_context(metrics, models, OpenChannelBoundaryData(phi_inflow=0.2); fluid_only=true))
    @test _fo_refused(() -> _fo_context(metrics, models, PartiallyOpenBoundaryData(
        top_opening=BoundaryOpening((0.0, 1.0); phi_inflow=[0, 0, 0, 0.1, 0, 0])); fluid_only=true))
    @test _fo_refused(() -> _fo_context(metrics, models, PartiallyOpenBoundaryData(
        bottom_opening=BoundaryInlet((0.0, 0.5); velocity=0.1, phi_inflow=0.3),
        top_opening=BoundaryOpening((0.0, 1.0))); fluid_only=true))
    # The same data are accepted by the complete scheme.
    @test _fo_context(metrics, models, OpenChannelBoundaryData(phi_inflow=0.2); fluid_only=false) isa IMEXContext

    context = _fo_context(metrics, models, OpenChannelBoundaryData(resource_inflow=1.0); fluid_only=true)
    work = allocate_imex_workspace(metrics)
    state = _fo_state(grid)
    make_velocity_compatible!(state, context, work)
    # A solid in the state, or a structural tensor other than the identity,
    # is refused by the initialization and by the step, before any change.
    for modify! in (s -> (s.phi[2, 3] = 0.1), s -> (s.phi[1, 1] = 1e-300),
                    s -> (s.sigma_xx[2, 2] = 1.01; s.sigma_yy[2, 2] = 1 / 1.01), s -> (s.sigma_xy[1, 2] = 1e-12))
        bad = _fo_copy(state)
        modify!(bad)
        before = _fo_copy(bad)
        @test _fo_refused(() -> make_velocity_compatible!(bad, context, allocate_imex_workspace(metrics)))
        @test _fo_refused(() -> integrate_step!(bad, 0.0, 0.01, context, allocate_imex_workspace(metrics)))
        @test all(isequal(getfield(bad, f), getfield(before, f)) for f in fieldnames(FSIState))
    end
    # A callable inflow indicator that becomes nonzero is refused at the
    # evaluation that samples it, and the step is not committed.
    late = OpenChannelBoundaryData(phi_inflow=(x, t) -> t > 0.015 ? 0.2 : 0.0, resource_inflow=1.0)
    context = _fo_context(metrics, models, late; fluid_only=true)
    work = allocate_imex_workspace(metrics)
    state = _fo_state(grid)
    make_velocity_compatible!(state, context, work)
    integrate_step!(state, 0.0, 0.01, context, work)
    before = _fo_copy(state)
    @test _fo_refused(() -> integrate_step!(state, 0.01, 0.01, context, work))
    @test all(isequal(getfield(state, f), getfield(before, f)) for f in fieldnames(FSIState))
    # Growth or consumption that would not vanish at phi = 0 are refused.
    constant = FSIModels(growth_source=NoGrowth(), viscosity=ConstantViscosity(0.05),
                         diffusivity=ConstantDiffusivity(0.05), resource_consumption=SaturatingResourceConsumption(0.3, 1.0),
                         phase_field_method=PirozzoliUWCDIPhaseField(N))
    F = EulerianFSI.TimeIntegrationIMEX
    samples = (openings = nothing,)
    @test _fo_refused(() -> F._pc_check_fluid_evaluation(zeros(N, N), samples, fill(1e-3, N, N), zeros(N, N), 0.0))
    @test _fo_refused(() -> F._pc_check_fluid_evaluation(zeros(N, N), samples, zeros(N, N), fill(1e-3, N, N), 0.0))
    @test _fo_refused(() -> F._pc_check_fluid_evaluation(fill(1e-3, N, N), samples, zeros(N, N), zeros(N, N), 0.0))
    @test F._pc_check_fluid_evaluation(zeros(N, N), samples, zeros(N, N), zeros(N, N), 0.0) === nothing
    @test _fo_context(metrics, constant, OpenChannelBoundaryData(); fluid_only=true) isa IMEXContext
end

@testset "Fluid-only configuration: equivalence with the complete scheme" begin
    for name in (:channel, :closed_cavity, :open_cavity, :inlet_channel)
        grid, metrics, models, boundary, initial, t0 = _fo_configuration(name)
        runs = map((false, true)) do fluid_only
            context = _fo_context(metrics, models, boundary; fluid_only=fluid_only, cfl_max=0.8)
            work = allocate_imex_workspace(metrics)
            state = _fo_copy(initial)
            make_velocity_compatible!(state, context, work; t=t0)
            t = t0
            reports = PredictorCorrectorStepReport[]
            rejected = 0
            entering = 0                 # faces of the bottom side with inflow (V > 0)
            for n in 1:12
                report, taken, rejections = integrate_step_admissible!(state, t, n == 5 ? 0.6 : 0.01, context, work)
                t += taken
                rejected += rejections
                entering += count(>(0), state.V[:, 1])
                push!(reports, report)
            end
            (state=state, reports=reports, t=t, rejected=rejected, entering=entering, cache=predictor_corrector_cache(work),
             pressure=diagnostic_pressure(state, t, context, work))
        end
        complete, fluid = runs
        @testset "$name" begin
            @test complete.rejected > 0 && complete.rejected == fluid.rejected
            @test isequal(complete.t, fluid.t)
            # (u, phi, c): equal, up to the signs of exact zeros.
            for f in (:U, :V, :phi, :resource)
                a, b = getfield(complete.state, f), getfield(fluid.state, f)
                @test a == b
            end
            @test all(iszero, fluid.state.phi) && all(iszero, complete.state.phi)
            @test complete.pressure == fluid.pressure
            # Every report entry of the flow, the indicator and the resource is
            # equal; only the log-tensor diagnostics differ.
            for (ra, rb) in zip(complete.reports, fluid.reports)
                for f in fieldnames(PredictorCorrectorStepReport)
                    f in _FO_PSI_FIELDS && continue
                    @test getfield(ra, f) == getfield(rb, f)
                end
            end
            # The complete scheme carries a passive logarithm; the fluid-only
            # scheme keeps Psi = 0 and B = I exactly.
            @test maximum(r.maximum_log_tensor_norm for r in complete.reports) > 1e-3
            @test all(r.maximum_log_tensor_norm == 0 for r in fluid.reports)
            @test all(iszero, fluid.cache.psi_p) && all(iszero, fluid.cache.psi_q)
            @test all(==(1.0), fluid.state.sigma_xx) && all(==(1.0), fluid.state.sigma_yy) &&
                  all(iszero, fluid.state.sigma_xy)
            @test maximum(abs, complete.cache.psi_p) > 1e-4
            # The aperture of the open cavity takes inflow on some of its faces.
            name === :open_cavity && @test complete.entering > 0 && complete.entering == fluid.entering
        end
    end
end

@testset "Fluid-only configuration: restart and insertion of a solid" begin
    grid, metrics, models, boundary, initial, _ = _fo_configuration(:channel)
    N = metrics.Nx
    context_fluid = _fo_context(metrics, models, boundary; fluid_only=true)
    context_complete = _fo_context(metrics, models, boundary; fluid_only=false)
    function precursor(context, steps; state=_fo_copy(initial), work=allocate_imex_workspace(metrics), t=0.0)
        t == 0.0 && make_velocity_compatible!(state, context, work)
        for n in 1:steps
            integrate_step!(state, t, 0.01, context, work)
            t += 0.01
        end
        return state, work, t
    end
    # Restart from the state and the workspace cache is bitwise.
    reference, reference_work, t_ref = precursor(context_fluid, 10)
    half, half_work, t_half = precursor(context_fluid, 5)
    saved_state, saved_cache = _fo_copy(half), predictor_corrector_cache(half_work)
    restarted_work = allocate_imex_workspace(metrics)
    restore_predictor_corrector_cache!(restarted_work, saved_cache)
    restarted, _, t_restart = precursor(context_fluid, 5; state=saved_state, work=restarted_work, t=t_half)
    @test isequal(t_restart, t_ref)
    @test all(isequal(getfield(reference, f), getfield(restarted, f)) for f in fieldnames(FSIState))
    @test isequal(predictor_corrector_cache(reference_work), predictor_corrector_cache(restarted_work))

    # Insertion with B = I after a fluid-only precursor and after a complete
    # one: the same solid, resource and velocity, hence the same continuation.
    complete, _, _ = precursor(context_complete, 10)
    @test maximum(abs, complete.sigma_xy) > 0                       # the passive memory of the complete run
    disk = [0.5 + 0.5 * tanh((0.2 - hypot(x - 0.5, y - 0.5)) / 0.05) for x in grid.x_p, y in grid.y_p]
    function continuation(precursor_state)
        state = _fo_copy(precursor_state)
        state.phi .= disk
        state.sigma_xx .= 1.0
        state.sigma_yy .= 1.0
        state.sigma_xy .= 0.0
        work = allocate_imex_workspace(metrics)
        make_velocity_compatible!(state, context_complete, work; t=t_ref)
        t = t_ref
        for n in 1:8
            integrate_step!(state, t, 0.01, context_complete, work)
            t += 0.01
        end
        return state, predictor_corrector_cache(work)
    end
    from_fluid, cache_fluid = continuation(reference)
    from_complete, cache_complete = continuation(complete)
    @test maximum(from_fluid.phi) > 0.5 && maximum(abs, cache_fluid.psi_p) > 0
    for f in fieldnames(FSIState)
        @test getfield(from_fluid, f) == getfield(from_complete, f)
    end
    @test cache_fluid.psi_p == cache_complete.psi_p && cache_fluid.psi_q == cache_complete.psi_q
    # A fluid-only context refuses the inserted solid.
    inserted = _fo_copy(reference)
    inserted.phi .= disk
    @test _fo_refused(() -> make_velocity_compatible!(inserted, context_fluid, allocate_imex_workspace(metrics)))
end

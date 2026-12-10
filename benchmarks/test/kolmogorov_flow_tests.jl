using Test
using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators

# Kolmogorov-type flow on the open strip: laminar states, restart of the
# precursor, insertion of a solid and the continuation controls.

const GBK = KolmogorovFlowBenchmark

function _kolmogorov_small(; N=16, dt_max=0.02, cfl_target=0.5)
    p = GBK.kolmogorov_parameters()
    p["N"] = N
    p["dt_max"] = dt_max
    p["cfl_target"] = cfl_target
    return p
end

@testset "Kolmogorov strip: precursor setup and forcing" begin
    p = _kolmogorov_small()
    sim, init = GBK.build_kolmogorov_precursor(p)
    # Exact fluxes of the curl: the projection changes the guess only by the
    # rounding of the sparse solve (operator scale 1/h, |u| about 1).
    @test init.constraint_linf <= 1e-11 && init.projection_change_max <= 1e-11
    @test all(==(0.0), sim.state.phi) && all(==(1.0), sim.state.sigma_xx) && all(==(0.0), sim.state.sigma_xy)
    @test sim.state.V[:, 1] == zeros(16) && maximum(abs, sim.state.V[:, end]) <= 1e-12
    force = sim.context.models.body_force
    @test force isa KolmogorovBodyForce                              # the production forcing, unchanged
    @test force.amplitude == (4pi)^2 / 500 && force.wavenumber == 4pi
    # With phi = 0 the growth vanishes and the mixture outflow is zero.
    rows = []
    @test GBK.advance!(sim, 0.1; on_step=(s, r, dt) -> push!(rows, r))[1] === :completed
    @test all(abs(r.ledger.growth_production[3]) == 0 for r in rows)
    @test all(abs(r.ledger.mixture_outflow[3]) <= 1e-13 for r in rows)
    @test GBK.precursor_monitor(sim, rows[end]) === nothing
    @test GBK.precursor_monitor(sim, merge((non_spd_cells = 2, maximum_log_tensor_norm = 20.0),)) isa String
end

@testset "Kolmogorov strip: exactly steady discrete laminar state" begin
    # A discrete force balancing the discrete operators at the face means of
    # the laminar profile makes that state an exact equilibrium of the scheme
    # (D u = 0, p = 0). This force is used only here; the production forcing
    # is the continuous KolmogorovBodyForce, whose discrete state differs from
    # the laminar profile by the truncation error.
    N = 16
    p = _kolmogorov_small(N=N)
    sim, _ = GBK.build_kolmogorov_precursor(p; perturbation=0.0)
    Ul, Vl = GBK.kolmogorov_laminar_face_means(sim.grid, p["n"])
    m = sim.context.models
    unforced = FSIModels(growth_source=m.growth_source, resource_consumption=m.resource_consumption,
                         viscosity=m.viscosity, diffusivity=m.diffusivity, elastic_stress=m.elastic_stress,
                         phase_field_method=m.phase_field_method)
    context0 = build_imex_context(sim.metrics, unforced; numerics=sim.context.numerics)
    F = predictor_corrector_tendencies(zeros(N, N), zeros(N, N), zeros(N, N), sim.state.resource, Ul, Vl, 0.0, context0)
    Fx, Fy = zeros(N + 1, N), zeros(N, N + 1)
    classified_velocity_arrays!(Fx, Fy, context0.scheme_operators, -(F.E .+ F.L * F.u))
    Fx[N + 1, :] .= Fx[1, :]
    balanced = FSIModels(growth_source=m.growth_source, resource_consumption=m.resource_consumption,
                         viscosity=m.viscosity, diffusivity=m.diffusivity, elastic_stress=m.elastic_stress,
                         phase_field_method=m.phase_field_method, body_force=GBK.TabulatedBodyForce(Fx, Fy))
    settings = GBK.ControllerSettings(dt_max=0.02, cfl_target=0.5)
    steady, _ = GBK.build_channel_simulation(p; N=N, boundary=sim.context.numerics.scheme.boundary,
        models=balanced, phi=zeros(N, N), resource=copy(sim.state.resource), U=Ul, V=Vl, settings=settings)
    @test GBK.advance!(steady, 0.5)[1] === :completed
    @test maximum(abs, steady.state.U .- Ul) <= 1e-12 && maximum(abs, steady.state.V) <= 1e-12
    @test maximum(abs, diagnostic_pressure(steady.state, 0.5, steady.context, steady.work)) <= 1e-11
    # The production forcing moves the same initial state by the truncation error.
    production, _ = GBK.build_channel_simulation(p; N=N, boundary=sim.context.numerics.scheme.boundary,
        models=m, phi=zeros(N, N), resource=copy(sim.state.resource), U=Ul, V=Vl, settings=settings)
    GBK.advance!(production, 0.5)
    @test maximum(abs, production.state.U .- Ul) > 1e-6
end

@testset "Kolmogorov strip: precursor restart is bitwise with rejections" begin
    # The Courant target is disabled and dt_max exceeds the admissible step, so
    # the scheme rejects and the controller halves on both sides of the checkpoint.
    p = _kolmogorov_small(dt_max=0.2, cfl_target=Inf)
    reference, _ = GBK.build_kolmogorov_precursor(p)
    @test GBK.advance!(reference, 0.4)[1] === :completed
    first_rejections = reference.controller.rejections
    @test GBK.advance!(reference, 0.8)[1] === :completed
    @test first_rejections >= 1 && reference.controller.rejections > first_rejections
    mktempdir() do dir
        sim, _ = GBK.build_kolmogorov_precursor(p)
        GBK.advance!(sim, 0.4)
        index = GBK.save_checkpoint(dir, sim; label="precursor")
        restarted, _ = GBK.build_kolmogorov_precursor(p)
        GBK.load_checkpoint!(restarted, index)
        @test GBK.advance!(restarted, 0.8)[1] === :completed
        for name in fieldnames(FSIState)
            @test isequal(getfield(reference.state, name), getfield(restarted.state, name))
        end
        @test isequal(predictor_corrector_cache(reference.work), predictor_corrector_cache(restarted.work))
        @test (reference.controller.steps, reference.controller.rejections) ==
              (restarted.controller.steps, restarted.controller.rejections)
        @test all(reference.ledger[k] === restarted.ledger[k] for k in GBK.LEDGER_KEYS)
        # Continuations check that the checkpoint belongs to their precursor.
        q = deepcopy(p)
        q["control"] = "none"
        @test GBK.build_kolmogorov_continuation(q, index).controller.t === 0.4
        q["Re"] = 400.0
        @test_throws ArgumentError GBK.build_kolmogorov_continuation(q, index)
    end
end

@testset "Kolmogorov strip: insertion and controls" begin
    p = _kolmogorov_small()
    sim, _ = GBK.build_kolmogorov_precursor(p)
    GBK.advance!(sim, 0.2)
    mktempdir() do dir
        index = GBK.save_checkpoint(dir, sim; label="precursor")
        for control in ("none", "elastic", "growing")
            q = deepcopy(p)
            q["control"] = control
            c = GBK.build_kolmogorov_continuation(q, index)
            resource = copy(c.state.resource)
            if control != "none"
                record = GBK.insert_solid!(c, q)
                @test record.time === 0.2
                # At N = 16 the full width 4h = 0.25 exceeds the radius 0.12, so
                # no cell is entirely solid; the volume is that of the profile,
                # computed independently by a radial integral.
                @test all(0 .<= c.state.phi .<= 1) && maximum(c.state.phi) > 0.5
                w = 4 / 16
                radial = 2pi * sum(GBK.interval_average(r -> GBK.compact_transition(0.12 - r, w) * r, a, a + 0.005, 8) * 0.005
                                   for a in 0.0:0.005:0.395)
                @test abs(record.phase_volume - radial) <= 1e-8
                @test all(==(1.0), c.state.sigma_xx) && all(==(0.0), c.state.sigma_xy)
                @test isequal(c.state.resource, resource)                       # the resource is kept
                @test !predictor_corrector_cache(c.work).psi_valid               # workspace reset
                @test record.constraint_linf <= 1e-11
                if control == "elastic"
                    @test record.correction_max <= 1e-11                         # no growth: already compatible
                else
                    @test record.correction_max > 1e-6                           # the new growth rate is imposed
                end
                @test c.ledger["origin_time"] === 0.2 && c.ledger["accepted_steps"] == 0
            end
            @test GBK.advance!(c, 0.3)[1] === :completed
            L = c.ledger
            @test abs(L["phase_change"] - (L["phase_production"] - L["phase_outflow"])) <= 1e-13
            control == "growing" && @test L["phase_production"] > 0
            control == "elastic" && @test L["phase_production"] == 0
        end
    end
end

@testset "Kolmogorov strip: fluid-only precursor" begin
    # The fluid-only precursor gives the velocity and resource of the complete
    # precursor (bitwise up to the signs of exact zeros) without the passive
    # log tensor; its checkpoints restart bitwise, are told apart from those
    # of the complete precursor, and the continuations after the insertion of
    # a solid with B = I are the same.
    p = _kolmogorov_small()
    q = deepcopy(p)
    q["precursor_model"] = "fluid_only"
    @test !haskey(GBK.precursor_parameters(p).values, "precursor_model")   # complete precursor unchanged
    @test GBK.parameter_hash(GBK.precursor_parameters(q)) != GBK.parameter_hash(GBK.precursor_parameters(p))
    bad = deepcopy(p)
    bad["precursor_model"] = "hydrodynamic"
    @test_throws ArgumentError GBK.precursor_parameters(bad)
    complete, _ = GBK.build_kolmogorov_precursor(p)
    fluid, _ = GBK.build_kolmogorov_precursor(q)
    @test fluid.context.numerics.scheme.fluid_only && !complete.context.numerics.scheme.fluid_only
    rows_complete, rows_fluid = [], []
    @test GBK.advance!(complete, 0.3; on_step=(s, r, dt) -> push!(rows_complete, r))[1] === :completed
    @test GBK.advance!(fluid, 0.3; on_step=(s, r, dt) -> push!(rows_fluid, r))[1] === :completed
    @test (complete.controller.steps, complete.controller.rejections) == (fluid.controller.steps, fluid.controller.rejections)
    for name in (:U, :V, :phi, :resource)
        @test getfield(complete.state, name) == getfield(fluid.state, name)
    end
    @test all(complete.ledger[k] == fluid.ledger[k] for k in GBK.LEDGER_KEYS)
    @test maximum(r.maximum_log_tensor_norm for r in rows_complete) > 1e-3
    @test all(r.maximum_log_tensor_norm == 0 for r in rows_fluid)
    @test all(==(1.0), fluid.state.sigma_xx) && all(==(0.0), fluid.state.sigma_xy)
    mktempdir() do dir
        index_complete = GBK.save_checkpoint(joinpath(dir, "complete"), complete; label="precursor")
        index_fluid = GBK.save_checkpoint(joinpath(dir, "fluid"), fluid; label="precursor")
        # Restart of the fluid-only precursor.
        restarted, _ = GBK.build_kolmogorov_precursor(q)
        GBK.load_checkpoint!(restarted, index_fluid)
        @test GBK.advance!(fluid, 0.5)[1] === :completed
        @test GBK.advance!(restarted, 0.5)[1] === :completed
        @test all(isequal(getfield(fluid.state, f), getfield(restarted.state, f)) for f in fieldnames(FSIState))
        @test isequal(predictor_corrector_cache(fluid.work), predictor_corrector_cache(restarted.work))
        @test all(fluid.ledger[k] === restarted.ledger[k] for k in GBK.LEDGER_KEYS)
        # A checkpoint is accepted only by the continuation of its own precursor.
        pc, qc = deepcopy(p), deepcopy(q)
        pc["control"] = qc["control"] = "growing"
        @test_throws ArgumentError GBK.build_kolmogorov_continuation(pc, index_fluid)
        @test_throws ArgumentError GBK.build_kolmogorov_continuation(qc, index_complete)
        # The continuations use the complete scheme; after the insertion with
        # B = I they agree.
        for control in ("elastic", "growing")
            pc["control"] = qc["control"] = control
            a = GBK.build_kolmogorov_continuation(pc, index_complete)
            b = GBK.build_kolmogorov_continuation(qc, index_fluid)
            @test !a.context.numerics.scheme.fluid_only && !b.context.numerics.scheme.fluid_only
            GBK.insert_solid!(a, pc)
            GBK.insert_solid!(b, qc)
            @test GBK.advance!(a, 0.45)[1] === :completed && GBK.advance!(b, 0.45)[1] === :completed
            @test maximum(a.state.phi) > 0.5
            for f in fieldnames(FSIState)
                @test getfield(a.state, f) == getfield(b.state, f)
            end
            @test all(a.ledger[k] == b.ledger[k] for k in GBK.LEDGER_KEYS)
        end
    end
end

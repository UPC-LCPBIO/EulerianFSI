using Test
using LinearAlgebra
using TOML
using EulerianFSI
using EulerianFSI.LogStructureTensor
using EulerianFSI.Operators: divergence

# Shared benchmark infrastructure: parameters, quadrature, initial conditions,
# diagnostics, output, controller, ledgers and checkpoints.

const GB = BenchmarkUtilities

@testset "Case parameters, overrides and manifests" begin
    p = GB.CaseParameters("demo", 2, ["N" => 16, "Ca" => 1.0, "label" => "a", "flag" => false,
                                      "mode" => :fast, "times" => [0.5, 1.0]])
    GB.apply_overrides!(p, ["--N=32", "--Ca=10/7", "--flag=true", "--mode=slow", "--times=0.25,0.75"])
    @test p["N"] === 32 && p["Ca"] == 10 / 7 && p["flag"] === true && p["mode"] === :slow
    @test p["times"] == [0.25, 0.75]
    @test_throws ArgumentError GB.apply_overrides!(p, ["--unknown=1"])
    @test_throws ArgumentError GB.apply_overrides!(p, ["N=3"])
    @test_throws ArgumentError (p["N"] = 1.5)
    q = GB.CaseParameters("demo", 2, ["times" => [0.25, 0.75], "mode" => :slow, "flag" => true,
                                      "label" => "a", "Ca" => 10 / 7, "N" => 32])
    @test GB.parameter_hash(p) == GB.parameter_hash(q)          # independent of order
    q["Ca"] = 10 / 7 + eps(10 / 7)
    @test GB.parameter_hash(p) != GB.parameter_hash(q)          # sensitive to the last bit
    mktempdir() do dir
        path = GB.write_run_manifest(joinpath(dir, "manifest.toml"), p; extra=Dict("note" => "x"))
        m = TOML.parsefile(path)
        @test m["case"] == "demo" && m["case_version"] == 2 && m["parameters"]["mode"] == "slow"
        @test m["parameter_hash"] == GB.parameter_hash(p)
        @test haskey(m["provenance"], "git_commit") && haskey(m["provenance"]["sha256"], "root_manifest")
        @test m["note"] == "x"
    end
end

@testset "Driver option for the BLAS threads" begin
    before = BLAS.get_num_threads()
    @test GB.configure_blas_threads!(["--N=3", "--blas_threads=2", "--mode=run"]) == ["--N=3", "--mode=run"]
    @test BLAS.get_num_threads() == 2
    @test isempty(GB.configure_blas_threads!(["--blas-threads=1"])) && BLAS.get_num_threads() == 1
    @test_throws ArgumentError GB.configure_blas_threads!(["--blas_threads=0"])
    @test_throws ArgumentError GB.configure_blas_threads!(["--blas_threads=two"])
    @test GB.configure_blas_threads!(["--N=3"]) == ["--N=3"]
    record = GB.provenance_record()
    @test record["blas_threads"] == 1 && record["julia_threads"] == Threads.nthreads()
    BLAS.set_num_threads(before)
end

@testset "Gauss-Legendre quadrature and averages" begin
    for n in 1:8
        x, w = GB.gauss_legendre(n)
        for degree in 0:(2n - 1)
            exact = iseven(degree) ? 2 / (degree + 1) : 0.0
            @test abs(sum(w .* x .^ degree) - exact) <= 1e-13
        end
    end
    # The averages use stored rules, bitwise equal to a fresh computation.
    bits(v) = reinterpret(UInt64, v)
    for n in 1:8
        x, w = GB.gauss_legendre(n)
        xs, ws = GB._stored_gauss_legendre(n)
        @test bits(xs) == bits(x) && bits(ws) == bits(w)
        @test GB._stored_gauss_legendre(n)[1] === xs
    end
    @test GB.interval_average(x -> x^3, 0.0, 2.0, 2) ≈ 2.0 atol=1e-14
    # Cell means distributed over threads equal the serial ones bitwise.
    stretched = generate_grid(1.0, 1.0, 12, 9; stretch_x=:uniform, stretch_y=:uniform)
    g(x, y) = exp(sin(3x) * y) + x^2
    @test bits(vec(GB.cell_averages(g, stretched; n=3, subdivisions=2, threaded=true))) ==
          bits(vec(GB.cell_averages(g, stretched; n=3, subdivisions=2)))
    grid = generate_grid(1.0, 1.0, 4, 4; stretch_x=:uniform, stretch_y=:uniform)
    A = GB.cell_averages((x, y) -> x^2 * y, grid; n=2)
    for j in 1:4, i in 1:4
        x0, x1, y0, y1 = grid.x_u[i], grid.x_u[i + 1], grid.y_v[j], grid.y_v[j + 1]
        exact = (x1^3 - x0^3) / 3 * (y1^2 - y0^2) / 2 / ((x1 - x0) * (y1 - y0))
        @test A[i, j] ≈ exact atol=1e-15
    end
end

@testset "Initial conditions: compact transition and exact face velocities" begin
    w = 0.1
    @test GB.compact_transition(-0.05, w) == 0.0 && GB.compact_transition(0.05, w) == 1.0
    @test GB.compact_transition(0.0, w) == 0.5
    @test all(0 <= GB.compact_transition(d, w) <= 1 for d in range(-0.2, 0.2; length=101))
    # Continuously differentiable at the edges of the transition.
    # The one-sided slopes vanish at the edges; a difference quotient with step
    # dh is bounded by half the curvature bound pi^2/(2 w^2) times dh.
    for d0 in (-w / 2, w / 2), dh in (1e-4, 1e-5)
        left = (GB.compact_transition(d0, w) - GB.compact_transition(d0 - dh, w)) / dh
        right = (GB.compact_transition(d0 + dh, w) - GB.compact_transition(d0, w)) / dh
        @test max(abs(left), abs(right)) <= pi^2 / (4 * w^2) * dh * (1 + 1e-6)
    end
    @test GB.disk_signed_distance(0.95, 0.5, (0.05, 0.5), 0.2; period_x=1.0) ≈ 0.1
    N = 16
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
    sdf(x, y) = GB.disk_signed_distance(x, y, (0.5, 0.5), 0.25; period_x=1.0)
    phi = GB.phase_cell_averages(sdf, grid; width=4 / N)
    @test all(0 .<= phi .<= 1) && phi[1, 1] == 0.0 && phi[N ÷ 2, N ÷ 2] == 1.0
    # The area of the continuous profile, by an independent radial integral;
    # a profile symmetric in the signed distance does not preserve pi R^2.
    radial = 2pi * sum(GB.interval_average(r -> GB.compact_transition(0.25 - r, 4 / N) * r, a, a + 0.01, 8) * 0.01
                       for a in 0.0:0.01:0.49)
    @test abs(GB.cell_integral(phi, metrics) - radial) <= 1e-10
    @test abs(radial - pi * 0.25^2) > 1e-3
    ones_avg = GB.cell_averages((x, y) -> 1.0, grid; n=7, subdivisions=3)
    @test all(==(1.0), ones_avg)                                     # the constant one is exact
    @test GB.phase_quadrature_check(sdf, grid; width=4 / N) <= 1e-5
    psi(x, y) = 0.01 / (2pi) * sin(2pi * x) * sin(pi * y)^2 - cos(4pi * y) / (4pi)
    U, V = GB.streamfunction_face_velocities(psi, grid)
    @test maximum(abs, divergence(U, V, metrics)) <= 1e-12
    @test U[N + 1, :] ≈ U[1, :] atol=1e-15
    @test maximum(abs, V[:, 1]) <= 1e-16 && maximum(abs, V[:, N + 1]) <= 1e-16
    # Face means of a linear field are its values at the face centres.
    U2, V2 = GB.face_mean_velocities((x, y) -> 1 + 2y, (x, y) -> 3x, grid)
    @test U2[3, 5] ≈ 1 + 2 * grid.y_p[5] atol=1e-14
    @test V2[4, 7] ≈ 3 * grid.x_p[4] atol=1e-14
end

@testset "Output tables and binary snapshots" begin
    mktempdir() do dir
        t = GB.CSVTable(joinpath(dir, "a.csv"), ["step", "x", "name"])
        GB.write_row!(t, (step=1, x=0.1, name="a,b"))
        GB.close_table!(t)
        lines = readlines(joinpath(dir, "a.csv"))
        @test lines[1] == "step,x,name" && lines[2] == "1,0.10000000000000001,\"a,b\""
        A = rand(3, 4)
        index = GB.write_field_snapshot(dir, "snap", Dict("A" => A); metadata=Dict("t" => GB.float_bits(0.1)))
        fields, meta = GB.read_field_snapshot(index)
        @test isequal(fields["A"], A) && GB.float_from_bits(meta["t"]) === 0.1
        open(joinpath(dir, "snap_A.f64"), "r+") do io
            seek(io, 8)
            write(io, 1.5)
        end
        @test_throws ErrorException GB.read_field_snapshot(index)
    end
end

# A small channel with growth, consumption, inflow and Dirichlet data.
function _small_channel(; N=8, dt_max=0.02, cfl_target=0.5, max_rejections=30)
    p = GB.CaseParameters("infrastructure_channel", 1, ["N" => N, "dt_max" => dt_max])
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    boundary = OpenChannelBoundaryData(
        phi_inflow=0.0, resource_inflow=1.0, resource_outlet=Dirichlet(1.0),
        outlet_pressure=(x, t) -> 0.1 * sin(2pi * x),
    )
    models = FSIModels(
        growth_source=SaturatingResourceGrowth(0.5, 0.5),
        resource_consumption=SaturatingResourceConsumption(0.5, 0.5),
        viscosity=HarmonicPhaseViscosity(0.05, 0.1),
        diffusivity=HarmonicPhaseDiffusivity(0.05, 0.02),
        elastic_stress=LinearInternalTensorStress(2.0),
        phase_field_method=PirozzoliUWCDIPhaseField(N; delta_normal=0.01),
    )
    sdf(x, y) = GB.disk_signed_distance(x, y, (0.5, 0.0), 0.35; period_x=1.0)
    phi = GB.phase_cell_averages(sdf, grid; width=4 / N)
    c = [0.8 + 0.2 * y for x in grid.x_p, y in grid.y_p]
    U = [0.3 * sin(2pi * x) for x in grid.x_u, y in grid.y_p]
    V = zeros(N, N + 1)
    settings = GB.ControllerSettings(dt_max=dt_max, cfl_target=cfl_target, max_rejections=max_rejections)
    return GB.build_channel_simulation(p; N=N, boundary=boundary, models=models, phi=phi, resource=c,
                                       U=U, V=V, settings=settings)
end

@testset "Shape and flow diagnostics" begin
    N = 64
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
    sdf(x, y) = GB.disk_signed_distance(x, y, (0.95, 0.5), 0.2; period_x=1.0)
    phi = GB.phase_cell_averages(sdf, grid; width=4 / N)
    s = GB.shape_metrics(phi, grid, metrics)
    @test abs(s.volume - pi * 0.04) <= 1e-3
    @test abs(s.centroid[1] - 0.95) <= 1e-3 && abs(s.centroid[2] - 0.5) <= 1e-3   # across the seam
    @test abs(s.moment_eigenvalues[1] - s.moment_eigenvalues[2]) <= 1e-4
    @test abs(s.perimeter - 2pi * 0.2) / (2pi * 0.2) <= 0.02
    @test abs(s.circularity - 1) <= 0.05
    @test s.minimum_top_distance ≈ 0.5 - 0.2 atol=2 / N
    # Kinetic energy, vorticity and modes of simple fields.
    sim, init = _small_channel(N=8)
    @test init.constraint_linf <= 1e-12
    ctx, m8 = sim.context, sim.metrics
    U = fill(2.0, 9, 8)
    V = zeros(8, 9)
    @test GB.kinetic_energy(U, V, ctx) ≈ 2.0 atol=1e-14          # u = 2 on the unit square
    @test GB.enstrophy(U, V, m8) > 0                           # wall and outlet shear layers
    g8 = generate_grid(1.0, 1.0, 8, 8; stretch_x=:uniform, stretch_y=:uniform)
    U = [sin(2pi * x) for x in g8.x_u, y in g8.y_p]
    E = GB.horizontal_mode_energies(U, V, m8; kmax=4)
    @test E[1] ≈ 0.25 atol=1e-14                     # (1/2) * <sin^2> = 1/4
    @test maximum(abs, E[2:end]) <= 1e-28
    st = GB.field_statistics(sim.state.resource, sim.state.phi, m8)
    @test st.mean ≈ 0.9 atol=1e-14
end

@testset "Controller: exact targets, ledgers and rejections" begin
    sim, _ = _small_channel()
    phase0 = GB.cell_integral(sim.state.phi, sim.metrics)
    resource0 = GB.cell_integral(sim.state.resource, sim.metrics)
    rows = []
    for target in (0.05, 0.1, 0.13)
        status, message = GB.advance!(sim, target; on_step=(s, r, dt) -> push!(rows, GB.step_row(s, r, dt)))
        @test status === :completed
        @test sim.controller.t === target
    end
    @test sim.controller.steps == length(rows) && all(r.dt <= 0.02 * (1 + 1e-12) for r in rows)
    L = sim.ledger
    @test abs(L["phase_change"] - (GB.cell_integral(sim.state.phi, sim.metrics) - phase0)) <= 1e-14
    @test abs(L["phase_change"] - (L["phase_production"] - L["phase_outflow"])) <= 1e-13
    @test abs(L["resource_change"] - (GB.cell_integral(sim.state.resource, sim.metrics) - resource0)) <= 1e-14
    flux = L["resource_source"] - L["resource_consumption"] - L["resource_advective_outflow"] -
           L["resource_diffusive_wall"] - L["resource_diffusive_outlet"]
    @test abs(L["resource_change"] - flux) <= 1e-13
    @test L["accepted_steps"] == sim.controller.steps
    @test Set(keys(first(rows) |> pairs |> Dict)) == Set(Symbol.(GB.STEP_COLUMNS))

    # With the Courant target disabled and a long maximum step, the first
    # attempts are rejected by the scheme and retried with halved steps.
    sim, _ = _small_channel(dt_max=2.0, cfl_target=Inf)
    log = []
    status, _ = GB.advance!(sim, 0.5; on_rejection=(s, err, dt) -> push!(log, (err.stage, dt, err.cfl)))
    @test status === :completed && sim.controller.t === 0.5
    @test sim.controller.rejections == length(log) >= 1
    @test all(entry[3] > 1.0 for entry in log)
    @test all(isfinite, sim.state.phi)

    # An exhausted rejection sequence fails without modifying the state.
    sim, _ = _small_channel(dt_max=2.0, cfl_target=Inf, max_rejections=0)
    before = deepcopy(sim.state)
    status, message = GB.advance!(sim, 0.5)
    @test status === :failed && occursin("InadmissibleTimeStep", message)
    @test isequal(sim.state.phi, before.phi) && sim.controller.steps == 0
end

@testset "Checkpoints continue adaptive runs with rejections bitwise" begin
    # Reference: an uninterrupted run through the targets 0.3 and 1.0; with the
    # Courant target disabled, each segment contains a rejected step.
    reference, _ = _small_channel(dt_max=0.5, cfl_target=Inf)
    rej_a = Ref(0)
    @test GB.advance!(reference, 0.3; on_rejection=(s, e, dt) -> rej_a[] += 1)[1] === :completed
    rejections_first = rej_a[]
    @test GB.advance!(reference, 1.0; on_rejection=(s, e, dt) -> rej_a[] += 1)[1] === :completed
    @test rejections_first >= 1 && rej_a[] > rejections_first      # rejections on both sides

    mktempdir() do dir
        first, _ = _small_channel(dt_max=0.5, cfl_target=Inf)
        GB.advance!(first, 0.3)
        index = GB.save_checkpoint(dir, first)
        # A fresh simulation of the same case, restored from the checkpoint.
        restarted, _ = _small_channel(dt_max=0.5, cfl_target=Inf)
        GB.load_checkpoint!(restarted, index)
        @test restarted.controller.t === 0.3
        @test GB.advance!(restarted, 1.0)[1] === :completed
        for name in fieldnames(FSIState)
            @test isequal(getfield(reference.state, name), getfield(restarted.state, name))
        end
        @test isequal(predictor_corrector_cache(reference.work), predictor_corrector_cache(restarted.work))
        @test reference.controller.steps == restarted.controller.steps
        @test reference.controller.rejections == restarted.controller.rejections
        @test reference.controller.last_dt === restarted.controller.last_dt
        for key in GB.LEDGER_KEYS
            @test reference.ledger[key] === restarted.ledger[key]
        end
        # Mismatched parameters and corrupted files are refused.
        other, _ = _small_channel(dt_max=0.25, cfl_target=Inf)
        @test_throws ArgumentError GB.load_checkpoint!(other, index)
        open(joinpath(dir, "checkpoint_cache_psi_p.f64"), "r+") do io
            write(io, 0.5)
        end
        fresh, _ = _small_channel(dt_max=0.5, cfl_target=Inf)
        @test_throws ErrorException GB.load_checkpoint!(fresh, index)
        @test fresh.controller.t === 0.0
    end
end

@testset "Solver options: selection, hash, manifests and checkpoints" begin
    L = LidDrivenCavityBenchmark
    K = KolmogorovFlowBenchmark
    p = L.lid_driven_cavity_parameters()
    @test GB.solver_options(p) == Dict("factorization_reuse" => "full", "closed_saddle_solver" => "bordered",
                                       "equal_viscosity" => "harmonic")
    hash = GB.parameter_hash(p)
    GB.apply_overrides!(p, ["--closed_saddle_solver=pinned", "--factorization_reuse=none", "--equal_viscosity=constant"])
    @test GB.parameter_hash(p) == hash                          # numerical options are not hashed
    @test GB.solver_scheme_keywords(p) == (factorization_reuse=:none, closed_saddle_solver=:pinned)
    @test !any(haskey(GB.parameters_dict(p), name) for name in GB.SOLVER_OPTION_NAMES)
    @test GB.phase_viscosity_model(p, 0.01, 0.01) isa ConstantViscosity
    @test GB.phase_viscosity_model(p, 0.01, 0.02) isa HarmonicPhaseViscosity
    p["equal_viscosity"] = :harmonic
    @test GB.phase_viscosity_model(p, 0.01, 0.01) isa HarmonicPhaseViscosity
    p["closed_saddle_solver"] = :dense
    @test_throws ArgumentError GB.solver_scheme_keywords(p)
    p["closed_saddle_solver"] = :pinned
    p["N"] = 8
    sim, _ = L.build_lid_driven_cavity(p)
    scheme = sim.context.numerics.scheme
    @test scheme.closed_saddle_solver === :pinned && scheme.factorization_reuse === :none
    mktempdir() do dir
        m = TOML.parsefile(GB.write_run_manifest(joinpath(dir, "manifest.toml"), p))
        @test m["provenance"]["solver_options"]["closed_saddle_solver"] == "pinned"
        defaults = deepcopy(p)
        defaults["closed_saddle_solver"] = :bordered
        defaults["factorization_reuse"] = :full
        @test m["parameter_hash"] == GB.parameter_hash(defaults) && !haskey(m["parameters"], "closed_saddle_solver")
        index = GB.save_checkpoint(joinpath(dir, "checkpoint"), sim)
        @test TOML.parsefile(index)["metadata"]["solver_options"]["factorization_reuse"] == "none"
        # A checkpoint continues with other solver options (the hash is that of the physics).
        q = deepcopy(p)
        q["closed_saddle_solver"] = :bordered
        other, _ = L.build_lid_driven_cavity(q)
        @test GB.load_checkpoint!(other, index) === other
    end
    # Cases without the option, and the precursor of the Kolmogorov flow, which
    # inherits the options of its case.
    @test GB.solver_options(GB.CaseParameters("plain", 1, ["N" => 4]))["closed_saddle_solver"] == "bordered"
    k = K.kolmogorov_parameters()
    precursor_hash = GB.parameter_hash(K.precursor_parameters(k))
    GB.apply_overrides!(k, ["--factorization_reuse=numeric", "--equal_viscosity=constant"])
    @test GB.parameter_hash(K.precursor_parameters(k)) == precursor_hash
    @test GB.solver_options(K.precursor_parameters(k))["factorization_reuse"] == "numeric"
    @test GB.solver_options(K.precursor_parameters(k))["equal_viscosity"] == "constant"
end

@testset "Checkpoint continuation: mathematical compatibility and bitwise reproduction" begin
    L = LidDrivenCavityBenchmark
    p = L.lid_driven_cavity_parameters()
    p["N"] = 8
    sim, _ = L.build_lid_driven_cavity(p)
    mktempdir() do dir
        index = GB.save_checkpoint(joinpath(dir, "checkpoint"), sim)
        meta = GB.read_field_snapshot(index)[2]
        same = GB.checkpoint_continuation(meta, sim)
        @test startswith(same["mathematical"], "compatible")
        # Same options and threads: only the code state of the tree may leave
        # the reproduction "not established" (uncommitted changes).
        @test same["bitwise"] in ("expected", "not established")
        @test !any(occursin("solver", d) || occursin("threads", d) for d in same["differences"])
        @test GB.checkpoint_continuation(index, sim) == same
        # A solver option that changes the rounding.
        q = deepcopy(p)
        q["closed_saddle_solver"] = :pinned
        pinned, _ = L.build_lid_driven_cavity(q)
        c = GB.checkpoint_continuation(meta, pinned)
        @test c["bitwise"] == "not expected" && startswith(c["mathematical"], "compatible")
        @test any(startswith(d, "closed_saddle_solver: bordered -> pinned") for d in c["differences"])
        # Another reuse mode: listed, without effect on the verdict.
        q = deepcopy(p)
        q["factorization_reuse"] = :none
        none, _ = L.build_lid_driven_cavity(q)
        c = GB.checkpoint_continuation(meta, none)
        @test c["bitwise"] == same["bitwise"]
        @test any(startswith(d, "factorization_reuse: full -> none") for d in c["differences"])
        # Other BLAS threads in the run that wrote the checkpoint.
        other_threads = deepcopy(meta)
        other_threads["provenance"]["blas_threads"] = meta["provenance"]["blas_threads"] + 1
        c = GB.checkpoint_continuation(other_threads, sim)
        @test c["bitwise"] == "not expected" && any(startswith(d, "blas_threads:") for d in c["differences"])
        # A checkpoint of an earlier version, without solver options or thread
        # counts: still mathematically compatible, reproduction not established.
        old = deepcopy(meta)
        delete!(old, "solver_options")
        delete!(old["provenance"], "julia_threads")
        c = GB.checkpoint_continuation(old, sim)
        @test c["bitwise"] == "not established" && startswith(c["mathematical"], "compatible")
        @test any(occursin("solver options: not recorded", d) for d in c["differences"])
        @test any(occursin("julia_threads: not recorded", d) for d in c["differences"])
        @test GB.checkpoint_continuation(meta, sim; parameters_checked=false)["mathematical"] ==
              "same case and grid; parameters not compared (check_parameters = false)"
        # The continuation is reported by the loader and does not change the restore.
        restored, _ = L.build_lid_driven_cavity(q)
        output = mktemp() do path, io
            redirect_stdout(io) do
                GB.load_checkpoint!(restored, index)
            end
            flush(io)
            read(path, String)
        end
        @test occursin("Checkpoint continuation", output) || same["bitwise"] == "expected"
        @test restored.state.U == sim.state.U && restored.controller.t == sim.controller.t
    end
end

using Test
using LinearAlgebra
using SparseArrays
using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.Operators: build_scalar_differential_operators, ScalarOperatorMemo, memoized_scalar_operators,
                             scalar_gradient

# Reuse of sparse factorizations (`SparseFactorizationCache`) and the
# `factorization_reuse` option of StructurePreservingPredictorCorrector. The
# trajectories use the configurations of the regression tests
# (`_reg_configuration`, predictor_corrector_regression_tests.jl, which is
# included before this file).

_bits(x::AbstractArray{Float64}) = reinterpret(UInt64, vec(collect(x)))
_bitwise(a, b) = size(a) == size(b) && _bits(a) == _bits(b)

function _cache_test_matrix(n; seed=1, shift=4.0)
    # A nonsymmetric sparse matrix with a fixed pattern and seed-dependent values.
    K = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(shift, n), 1 => fill(-0.5, n - 1), 7 => fill(0.25, n - 7))
    vals = nonzeros(K)
    for k in eachindex(vals)
        vals[k] *= 1 + 0.1 * sin(seed * k)
    end
    return K
end

@testset "Sparse factorization cache: reuse, replacement and ownership" begin
    n = 60
    K1 = _cache_test_matrix(n; seed=1)
    K2 = _cache_test_matrix(n; seed=2)                 # same pattern, other values
    K3 = K1 + sparse([1], [n], [0.3], n, n)            # other pattern
    rhs = collect(range(-1.0, 2.0; length=n))
    reference(K) = lu(K) \ rhs

    cache = SparseFactorizationCache()
    @test cache.mode === :full
    @test_throws ArgumentError SparseFactorizationCache(mode=:sometimes)

    # First solve: a factorization; the same matrix again: a reuse, bitwise equal.
    @test _bitwise(cached_sparse_solve(cache, :a, K1, rhs), reference(K1))
    @test _bitwise(cached_sparse_solve(cache, :a, copy(K1), rhs), reference(K1))
    s = factorization_cache_statistics(cache)
    @test (s.solves, s.reuses, s.factorizations, s.symbolic_reuses) == (2, 1, 1, 0)
    @test s.roles == [:a]
    @test s.factor_bytes > 0 && s.matrix_bytes > 0

    # Same pattern, other values: refactorized with the symbolic analysis of
    # the replaced entry; the solution equals that of a fresh factorization.
    @test _bitwise(cached_sparse_solve(cache, :a, K2, rhs), reference(K2))
    @test factorization_cache_statistics(cache).symbolic_reuses == 1
    # Back to K1: the entry now holds K2, so K1 is factorized again.
    @test _bitwise(cached_sparse_solve(cache, :a, K1, rhs), reference(K1))
    @test factorization_cache_statistics(cache).reuses == 1
    # Another pattern: a fresh factorization.
    @test _bitwise(cached_sparse_solve(cache, :a, K3, rhs), reference(K3))
    s = factorization_cache_statistics(cache)
    @test (s.factorizations, s.symbolic_reuses) == (4, 2)

    # Roles are independent.
    @test _bitwise(cached_sparse_solve(cache, :b, K1, rhs), reference(K1))
    @test _bitwise(cached_sparse_solve(cache, :a, K3, rhs), reference(K3))
    @test factorization_cache_statistics(cache).roles == [:a, :b]

    # The cache owns its key: modifying the caller's matrix after a solve
    # cannot make a stale factorization match.
    K4 = copy(K1)
    cached_sparse_solve(cache, :c, K4, rhs)
    nonzeros(K4)[3] += 1.0
    before = factorization_cache_statistics(cache).reuses
    @test _bitwise(cached_sparse_solve(cache, :c, K4, rhs), reference(K4))
    @test factorization_cache_statistics(cache).reuses == before

    # A value change that only flips the sign of a zero is a different key
    # (bit patterns are compared), and a new exact zero entry is not reused
    # symbolically.
    Kz = copy(K1)
    nonzeros(Kz)[5] = 0.0
    cached_sparse_solve(cache, :z, Kz, rhs)
    Kneg = copy(Kz)
    nonzeros(Kneg)[5] = -0.0
    before = factorization_cache_statistics(cache)
    @test _bitwise(cached_sparse_solve(cache, :z, Kneg, rhs), reference(Kneg))
    after = factorization_cache_statistics(cache)
    @test after.reuses == before.reuses
    @test after.symbolic_reuses == before.symbolic_reuses + 1
    before = after
    @test _bitwise(cached_sparse_solve(cache, :z, K1, rhs), reference(K1))
    after = factorization_cache_statistics(cache)
    @test after.symbolic_reuses == before.symbolic_reuses      # the zero entry differs
    @test after.factorizations == before.factorizations + 1

    # A singular matrix leaves its role empty; the next solve factorizes anew.
    Ks = copy(K2)
    Ks[:, 2] .= 0.0
    @test_throws Exception cached_sparse_solve(cache, :a, Ks, rhs)
    @test !(:a in factorization_cache_statistics(cache).roles)
    @test _bitwise(cached_sparse_solve(cache, :a, K2, rhs), reference(K2))

    # :numeric reuses identical matrices only; :none never stores anything.
    numeric = SparseFactorizationCache(mode=:numeric)
    cached_sparse_solve(numeric, :a, K1, rhs)
    @test _bitwise(cached_sparse_solve(numeric, :a, K2, rhs), reference(K2))
    @test factorization_cache_statistics(numeric).symbolic_reuses == 0
    none = SparseFactorizationCache(mode=:none)
    @test _bitwise(cached_sparse_solve(none, :a, K1, rhs), reference(K1))
    @test _bitwise(cached_sparse_solve(none, :a, K1, rhs), reference(K1))
    s = factorization_cache_statistics(none)
    @test (s.reuses, s.factorizations, isempty(s.roles)) == (0, 2, true)
    @test _bitwise(cached_sparse_solve(nothing, :a, K1, rhs), reference(K1))

    # deepcopy gives an empty cache of the same mode (UMFPACK objects are not
    # duplicated); emptying frees every entry.
    copied = deepcopy(cache)
    @test copied.mode === cache.mode
    @test isempty(factorization_cache_statistics(copied).roles)
    @test _bitwise(cached_sparse_solve(copied, :a, K1, rhs), reference(K1))
    empty_factorization_cache!(cache)
    @test isempty(factorization_cache_statistics(cache).roles)
    @test _bitwise(cached_sparse_solve(cache, :a, K1, rhs), reference(K1))
end

@testset "Viscous operator memo and saddle systems assembled from equal data" begin
    c = _reg_configuration(:closed_cavity)
    context = build_imex_context(c.metrics, c.models;
                                 numerics=IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=c.boundary)))
    ops = context.scheme_operators
    Nx, Ny = c.metrics.Nx, c.metrics.Ny
    nu1 = [0.05 + 0.01 * sin(i + 2j) for i in 1:Nx, j in 1:Ny]
    nu2 = nu1 .* 1.5
    nu3 = nu1 .+ 0.01
    fresh(nu) = build_classified_viscous_operator(ops, nu)
    same(A, B) = A.colptr == B.colptr && A.rowval == B.rowval && _bitwise(A.nzval, B.nzval)

    memo = ViscousOperatorMemo()
    L1 = memoized_viscous_operator(memo, ops, nu1)
    @test same(L1, fresh(nu1))
    @test memoized_viscous_operator(memo, ops, copy(nu1)) === L1
    L2 = memoized_viscous_operator(memo, ops, nu2)
    @test same(L2, fresh(nu2)) && memoized_viscous_operator(memo, ops, nu1) === L1
    memoized_viscous_operator(memo, ops, nu3)                 # evicts nu1 (capacity 2)
    @test memoized_viscous_operator(memo, ops, nu1) !== L1
    @test (memo.hits, memo.assemblies) == (2, 4)
    nu_next = copy(nu1); nu_next[1] = nextfloat(nu1[1])          # one ulp is another key
    @test memoized_viscous_operator(memo, ops, nu_next) !== memoized_viscous_operator(memo, ops, nu1)
    @test memoized_viscous_operator(nothing, ops, nu1) !== L1

    # Saddle solves: data equal to those of the stored entry skip the
    # assembly; any change of L, b or gamma assembles and refactorizes.
    nu_count = length(ops.cell_volume)
    r = [0.1 * cos(k) for k in 1:ops.nfree]
    g = zeros(nu_count)
    reference(L, b, gamma) = solve_classified_saddle(ops, L, b, gamma, r, g)
    cache = SparseFactorizationCache()
    solve(L, b, gamma) = solve_classified_saddle(ops, L, b, gamma, r, g; factorizations=cache, role=:s)
    bits_of(x) = vcat(x.u, x.p, [x.multiplier])
    for (L, b, gamma) in ((L1, 0.01, 0.01), (L1, 0.01, 0.01), (copy(L1), 0.01, 0.01), (L2, 0.01, 0.01),
                          (L2, 0.005, 0.01), (L2, 0.005, 0.02), (L2, 0.005, 0.02))
        @test _bitwise(bits_of(solve(L, b, gamma)), bits_of(reference(L, b, gamma)))
    end
    s = factorization_cache_statistics(cache)
    # Three consecutive changes made the role volatile: its numeric factors
    # were freed after each solve, so the final repetition recomputes them
    # once from the stored matrix (a reuse that costs a factorization).
    @test (s.solves, s.reuses, s.factorizations) == (7, 3, 5)
    @test s.numeric_releases == 2
    # A modified operator with the same pattern is not taken for the stored one.
    L4 = copy(L2); nonzeros(L4)[1] *= 2
    @test _bitwise(bits_of(solve(L4, 0.005, 0.02)), bits_of(reference(L4, 0.005, 0.02)))
    @test factorization_cache_statistics(cache).reuses == 3
end

# Trajectory of a regression configuration with a given reuse mode: the final
# fields, the step reports, the diagnostic pressure and the cache counters.
function _cache_run(name::Symbol, mode::Symbol; steps=nothing, work=nothing, state=nothing, t0=nothing,
                    closed=:bordered)
    c = _reg_configuration(name)
    scheme = StructurePreservingPredictorCorrector(boundary=c.boundary, cfl_max=c.cfl_max, factorization_reuse=mode,
                                                   closed_saddle_solver=closed)
    context = build_imex_context(c.metrics, c.models; numerics=IMEXNumerics(scheme=scheme))
    if work === nothing
        work = allocate_imex_workspace(c.metrics)
        state = c.state
        make_velocity_compatible!(state, context, work; t=c.t0)
        t0 = c.t0
    end
    t = t0
    reports = []
    for n in 1:(steps === nothing ? c.steps : steps)
        report, taken, _ = integrate_step_admissible!(state, t, n == c.reject_at ? 0.5 : c.dt, context, work)
        t += taken
        push!(reports, report)
    end
    pressure = diagnostic_pressure(state, t, context, work)
    return (state=state, work=work, context=context, t=t, reports=reports, pressure=pressure,
            cache=predictor_corrector_cache(work),
            statistics=factorization_cache_statistics(work.predictor_corrector.factorizations))
end

_report_values(r) = [Float64(getfield(r, f)) for f in fieldnames(typeof(r)) if getfield(r, f) isa Real]

function _same_trajectory(a, b)
    same = isequal(a.t, b.t) && length(a.reports) == length(b.reports)
    for f in (:U, :V, :phi, :resource, :sigma_xx, :sigma_yy, :sigma_xy)
        same &= _bitwise(getfield(a.state, f), getfield(b.state, f))
    end
    same &= _bitwise(a.cache.psi_p, b.cache.psi_p) && _bitwise(a.cache.psi_q, b.cache.psi_q)
    same &= _bitwise(a.pressure, b.pressure)
    for (ra, rb) in zip(a.reports, b.reports)
        same &= _bitwise(_report_values(ra), _report_values(rb))
        same &= isequal(ra.ledger, rb.ledger)
    end
    return same
end

@testset "Factorization memory: numeric factors of changing matrices and released entries" begin
    n = 60
    K = [_cache_test_matrix(n; seed=k) for k in 1:4]           # one pattern, four value sets
    rhs = collect(range(-1.0, 2.0; length=n))
    reference(A) = lu(A) \ rhs
    for mode in (:full, :numeric)
        cache = SparseFactorizationCache(mode=mode)
        stats() = factorization_cache_statistics(cache)
        @test _bitwise(cached_sparse_solve(cache, :a, K[1], rhs), reference(K[1]))
        @test stats().roles_with_numeric == [:a]                 # one change: kept
        @test _bitwise(cached_sparse_solve(cache, :a, K[2], rhs), reference(K[2]))
        @test stats().roles_with_numeric == Symbol[]             # two changes: freed after the solve
        @test stats().roles == [:a]                              # the symbolic analysis and the key remain
        bytes_released = stats().factor_bytes
        @test _bitwise(cached_sparse_solve(cache, :a, K[3], rhs), reference(K[3]))
        @test stats().numeric_releases == 2
        # The matrix repeats: the numeric factors are recomputed once from the
        # stored copy, then kept and reused.
        before = stats()
        @test _bitwise(cached_sparse_solve(cache, :a, copy(K[3]), rhs), reference(K[3]))
        after = stats()
        @test (after.reuses, after.factorizations) == (before.reuses + 1, before.factorizations + 1)
        @test after.roles_with_numeric == [:a]
        @test after.factor_bytes > bytes_released
        @test _bitwise(cached_sparse_solve(cache, :a, K[3], rhs), reference(K[3]))
        @test stats().factorizations == after.factorizations     # a plain reuse
        @test stats().numeric_releases == 2
        @test _bitwise(cached_sparse_solve(cache, :a, K[4], rhs), reference(K[4]))
        @test stats().roles_with_numeric == [:a]                 # one change after a reuse: kept
        # An explicitly released entry is gone; the next solve factorizes anew.
        release_factorization!(cache, :a)
        @test isempty(stats().roles)
        @test _bitwise(cached_sparse_solve(cache, :a, K[4], rhs), reference(K[4]))
        release_factorization!(cache, :absent)
        release_factorization!(nothing, :a)
    end

    # Saddle systems: a role whose operator changes keeps no numeric factors
    # between solves, and every solution equals the uncached one bitwise.
    c = _reg_configuration(:closed_cavity)
    context = build_imex_context(c.metrics, c.models;
                                 numerics=IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=c.boundary)))
    ops = context.scheme_operators
    Nx, Ny = c.metrics.Nx, c.metrics.Ny
    r = [0.1 * cos(k) for k in 1:ops.nfree]
    g = zeros(length(ops.cell_volume))
    bits_of(x) = vcat(x.u, x.p, [x.multiplier])
    for closed in (:bordered, :pinned)
        cache = SparseFactorizationCache()
        for k in 1:4
            L = build_classified_viscous_operator(ops, [0.05 + 0.01k * sin(i + 2j) for i in 1:Nx, j in 1:Ny])
            x = solve_classified_saddle(ops, L, 0.01, 0.01, r, g; factorizations=cache, role=:s, closed_solver=closed)
            @test _bitwise(bits_of(x), bits_of(solve_classified_saddle(ops, L, 0.01, 0.01, r, g; closed_solver=closed)))
            @test factorization_cache_statistics(cache).roles_with_numeric == (k == 1 ? [:s] : Symbol[])
        end
    end

    # The compatible projection of the initial velocity keeps no factorization.
    run = _cache_run(:closed_cavity, :full; steps=1)
    @test !(:compatible in factorization_cache_statistics(run.work.predictor_corrector.factorizations).roles)
end

@testset "Scalar operator memo of the phase boundary conditions" begin
    c = _reg_configuration(:closed_cavity)
    metrics = c.metrics
    Nx, Ny = metrics.Nx, metrics.Ny
    bc() = BoundaryConditionSetup(Neumann(0.0), Neumann(0.0), Neumann(0.0), Neumann(0.0))
    same(A, B) = A.colptr == B.colptr && A.rowval == B.rowval && _bitwise(A.nzval, B.nzval)
    fresh = build_scalar_differential_operators(metrics, bc())
    memo = ScalarOperatorMemo()
    ops1 = memoized_scalar_operators(memo, metrics, bc())
    @test same(ops1.gradient_x, fresh.gradient_x) && same(ops1.gradient_y, fresh.gradient_y)
    @test _bitwise(ops1.gradient_bc_x, fresh.gradient_bc_x) && _bitwise(ops1.gradient_bc_y, fresh.gradient_bc_y)
    @test memoized_scalar_operators(memo, metrics, bc()) === ops1          # equal conditions, new object
    other = BoundaryConditionSetup(Neumann(-0.0), Neumann(0.0), Neumann(0.0), Neumann(0.0))
    @test memoized_scalar_operators(memo, metrics, other) !== ops1        # -0.0 is another key
    third = BoundaryConditionSetup(Neumann(0.0), Neumann(0.0), Neumann(0.0), Dirichlet(0.5))
    memoized_scalar_operators(memo, metrics, third)                       # evicts the first (capacity 2)
    @test memoized_scalar_operators(memo, metrics, bc()) !== ops1
    @test (memo.hits, memo.assemblies) == (1, 4)
    @test memoized_scalar_operators(nothing, metrics, bc()) !== ops1
    @test isempty(deepcopy(memo).operators)
    phi = [0.5 + 0.4 * tanh(4 * (i - Nx / 2) / Nx) * cos(j / 3) for i in 1:Nx, j in 1:Ny]
    gx, gy = scalar_gradient(phi, metrics, third)
    mx, my = scalar_gradient(phi, metrics, third; memo=memo)
    @test _bitwise(gx, mx) && _bitwise(gy, my)

    # In a run the operators of the phase conditions are assembled once per
    # distinct set of conditions, and the trajectory is that of the reference
    # path (`factorization_reuse = :none`, no memo).
    run = _cache_run(:closed_cavity, :full)
    scalar = run.work.predictor_corrector.scalar_operators
    @test scalar.assemblies == 1 && scalar.hits > 0
    @test _same_trajectory(run, _cache_run(:closed_cavity, :none))
end

# Two contexts with the same grid dimensions but other grid operators: a
# closed cavity on [0, L]^2 (8 x 8 square cells), or a partially open cavity of
# the regression configurations. The viscosity is the same constant in all.
function _context_pair_case(name::Symbol; side=1.0, closed=:bordered)
    if name === :closed
        grid, metrics = _reg_metrics(side, side, 8, 8)
        boundary = ClosedDomainBoundaryData(top_velocity=_reg_lid(2.0), resource_top=Dirichlet(1.0))
        models = _reg_models(1 / 8; growth=NoGrowth(), viscosity=ConstantViscosity(0.05))
    else
        c = _reg_configuration(:open_cavity)
        grid, metrics = _reg_metrics(1.0, 1.0, 8, 8)
        boundary = c.boundary
        models = _reg_models(1 / 8; viscosity=ConstantViscosity(0.05))
    end
    scheme = StructurePreservingPredictorCorrector(boundary=boundary, closed_saddle_solver=closed)
    context = build_imex_context(metrics, models; numerics=IMEXNumerics(scheme=scheme))
    return (context=context, grid=grid, metrics=metrics)
end

function _context_pair_run(case, work; steps=3, dt=0.01)
    state = _reg_disk_state(case.grid)
    make_velocity_compatible!(state, case.context, work; t=0.0)
    t = 0.0
    for _ in 1:steps
        _, taken, _ = integrate_step_admissible!(state, t, dt, case.context, work)
        t += taken
    end
    return (state=state, pressure=diagnostic_pressure(state, t, case.context, work))
end

@testset "Caches reused with another context of the same dimensions" begin
    A = _context_pair_case(:closed; side=1.0)
    B = _context_pair_case(:closed; side=2.0)
    opsA, opsB = A.context.scheme_operators, B.context.scheme_operators
    @test (opsA.nfree, length(opsA.cell_volume)) == (opsB.nfree, length(opsB.cell_volume)) && opsA.D != opsB.D
    same(X, Y) = X.colptr == Y.colptr && X.rowval == Y.rowval && _bitwise(X.nzval, Y.nzval)

    # Viscous operators: an equal viscosity with other grid operators is
    # assembled again; the memo belongs to the operators it was filled for.
    nu = fill(0.05, 8, 8)
    memo = ViscousOperatorMemo()
    LA = memoized_viscous_operator(memo, opsA, nu)
    LB = memoized_viscous_operator(memo, opsB, nu)
    @test LB !== LA && same(LB, build_classified_viscous_operator(opsB, nu)) && !same(LA, LB)
    @test memo.invalidations == 1 && memoized_viscous_operator(memo, opsB, copy(nu)) === LB
    @test same(memoized_viscous_operator(memo, opsA, nu), build_classified_viscous_operator(opsA, nu))
    @test memo.invalidations == 2 && isempty(deepcopy(memo).operators) && deepcopy(memo).owner === nothing

    # Saddle systems: the same L, b and gamma with other grid operators are
    # assembled and factorized again (bordered and pinned closed solves).
    r = [0.1 * cos(k) for k in 1:opsA.nfree]
    g = zeros(length(opsA.cell_volume))
    bits_of(x) = vcat(x.u, x.p, [x.multiplier])
    for L in (spzeros(opsA.nfree, opsA.nfree), build_classified_viscous_operator(opsA, nu)), closed in (:bordered, :pinned)
        cache = SparseFactorizationCache()
        solve(ops) = solve_classified_saddle(ops, L, 0.01, 0.01, r, g; factorizations=cache, role=:s, closed_solver=closed)
        reference(ops) = solve_classified_saddle(ops, L, 0.01, 0.01, r, g; closed_solver=closed)
        @test _bitwise(bits_of(solve(opsA)), bits_of(reference(opsA)))
        @test _bitwise(bits_of(solve(opsA)), bits_of(reference(opsA)))
        @test factorization_cache_statistics(cache).reuses == 1               # same context: reused
        @test _bitwise(bits_of(solve(opsB)), bits_of(reference(opsB)))
        @test _bitwise(bits_of(solve(opsA)), bits_of(reference(opsA)))
        @test factorization_cache_statistics(cache).reuses == 1               # other context: not reused
    end

    # Scalar operators of the phase boundary conditions: keyed on the metrics.
    bc = BoundaryConditionSetup(Neumann(0.0), Neumann(0.0), Neumann(0.0), Neumann(0.0))
    scalar = ScalarOperatorMemo()
    SA = memoized_scalar_operators(scalar, A.metrics, bc)
    SB = memoized_scalar_operators(scalar, B.metrics, bc)
    fresh = build_scalar_differential_operators(B.metrics, bc)
    @test SB !== SA && all(same(getfield(SB, f), getfield(fresh, f)) for f in fieldnames(typeof(fresh))
                           if getfield(fresh, f) isa SparseMatrixCSC)

    # The workspace of one simulation used for another: bitwise the
    # trajectory of a fresh workspace (other geometry; other boundary
    # classification on the same grid; pinned closed solve).
    for (first, second) in ((A, B), (_context_pair_case(:closed), _context_pair_case(:open)),
                            (_context_pair_case(:closed; closed=:pinned), _context_pair_case(:closed; side=2.0, closed=:pinned)))
        shared = allocate_imex_workspace(first.metrics)
        _context_pair_run(first, shared)
        reused = _context_pair_run(second, shared)
        fresh_run = _context_pair_run(second, allocate_imex_workspace(second.metrics))
        @test all(_bitwise(getfield(reused.state, f), getfield(fresh_run.state, f))
                  for f in (:U, :V, :phi, :resource, :sigma_xx, :sigma_yy, :sigma_xy))
        @test _bitwise(reused.pressure, fresh_run.pressure)
    end
end

@testset "Factorization reuse: trajectories bitwise equal to fresh factorizations" begin
    @test_throws ArgumentError StructurePreservingPredictorCorrector(factorization_reuse=:always)
    @test StructurePreservingPredictorCorrector().factorization_reuse === :full
    for name in _REG_CONFIGURATIONS
        reference = _cache_run(name, :none)
        @test reference.statistics.factorizations == 0      # :none bypasses the workspace cache
        for mode in (:numeric, :full)
            result = _cache_run(name, mode)
            @test _same_trajectory(reference, result)
            s = result.statistics
            @test s.solves == s.reuses + s.factorizations
            mode === :numeric && @test s.symbolic_reuses == 0
        end
    end
    # Constant viscosity and a fixed step: after the first step both saddle
    # systems repeat exactly and are not factorized again.
    fluid = _cache_run(:channel_fluid, :full)
    steps = length(fluid.reports)
    @test fluid.statistics.reuses >= 2 * (steps - 1)
    memo = fluid.work.predictor_corrector.viscous_operators
    @test memo.assemblies == 1 && memo.hits >= 2 * steps - 1
    @test _cache_run(:channel_fluid, :none).work.predictor_corrector.viscous_operators.assemblies == 0
    # Variable viscosity: the saddle systems change every step; their symbolic
    # analyses are reused.
    solid = _cache_run(:channel_solid, :full)
    @test solid.statistics.symbolic_reuses >= 2 * (length(solid.reports) - 1)
end

@testset "Factorization reuse: rejected steps, copied workspaces and restored caches" begin
    # A forced rejection (channel_callable rejects a step) leaves no stale
    # entry: the trajectory equals that of fresh factorizations (tested
    # above); here the retry is also compared with a copy of the workspace.
    for name in (:channel_callable, :closed_cavity, :inlet_channel)
        c = _reg_configuration(name)
        half = max(1, c.steps ÷ 2)
        first = _cache_run(name, :full; steps=half)
        # Continue in the same workspace and in a deep copy of it (an empty cache).
        copy_state = deepcopy(first.state)
        copy_work = deepcopy(first.work)
        @test isempty(factorization_cache_statistics(copy_work.predictor_corrector.factorizations).roles)
        a = _cache_run(name, :full; steps=c.steps - half, work=first.work, state=first.state, t0=first.t)
        b = _cache_run(name, :full; steps=c.steps - half, work=copy_work, state=copy_state, t0=first.t)
        @test _same_trajectory(a, b)
        # A restored scheme cache in a fresh workspace (as after a checkpoint).
        c2 = _cache_run(name, :none; steps=half)
        fresh = allocate_imex_workspace(c.metrics)
        restore_predictor_corrector_cache!(fresh, c2.cache)
        d = _cache_run(name, :full; steps=c.steps - half, work=fresh, state=c2.state, t0=c2.t)
        @test _same_trajectory(a, d)
    end
end

@testset "Closed domains: pinned pressure against the bordered system" begin
    @test_throws ArgumentError StructurePreservingPredictorCorrector(closed_saddle_solver=:dense)
    @test StructurePreservingPredictorCorrector().closed_saddle_solver === :bordered
    c = _reg_configuration(:closed_cavity)
    context = build_imex_context(c.metrics, c.models;
                                 numerics=IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=c.boundary)))
    ops = context.scheme_operators
    Nx, Ny = c.metrics.Nx, c.metrics.Ny
    W = ops.cell_volume
    L = build_classified_viscous_operator(ops, [0.05 + 0.02 * cos(i - 2j) for i in 1:Nx, j in 1:Ny])
    r = [sin(0.3k) for k in 1:ops.nfree]
    g = [0.1 * cos(0.7k) for k in eachindex(W)]
    g .-= sum(W .* g) / sum(W)                       # compatible data
    @test_throws ArgumentError solve_classified_saddle(ops, L, 0.01, 0.01, r, g .+ 1.0; closed_solver=:sometimes)
    for (b, gamma) in ((0.01, 0.01), (0.005, 0.01), (0.0, 1.0))
        bordered = solve_classified_saddle(ops, L, b, gamma, r, g)
        pinned = solve_classified_saddle(ops, L, b, gamma, r, g; closed_solver=:pinned)
        scale_u = maximum(abs, bordered.u)
        @test maximum(abs.(pinned.u .- bordered.u)) <= 1e-11 * scale_u
        @test maximum(abs.(pinned.p .- bordered.p)) <= 1e-11 * maximum(abs, bordered.p)
        @test abs(sum(W .* pinned.p)) <= 1e-12 * sum(W .* abs.(pinned.p))
        divergence_scale = maximum(abs.(ops.D) * abs.(pinned.u))
        @test maximum(abs.(ops.D * pinned.u .- g)) <= 1e-13 * divergence_scale
        @test abs(pinned.multiplier) <= 1e-13 * max(maximum(abs, g), 1.0)
        # The momentum rows of the bordered system.
        momentum = pinned.u .- b .* (L * pinned.u) .+ gamma .* (ops.H * pinned.p) .- r
        @test maximum(abs, momentum) <= 1e-12 * (maximum(abs, r) + scale_u)
    end
    # Incompatible data are refused before any solve, as for the bordered system.
    @test_throws ArgumentError solve_classified_saddle(ops, L, 0.01, 0.01, r, g .+ 1.0; closed_solver=:pinned)

    # Trajectories: the pinned solve agrees with the bordered one to rounding,
    # and is bitwise the same with and without reuse of its factorizations.
    reference = _cache_run(:closed_cavity, :full)
    pinned_none = _cache_run(:closed_cavity, :none; closed=:pinned)
    pinned = _cache_run(:closed_cavity, :full; closed=:pinned)
    @test _same_trajectory(pinned_none, pinned)
    @test pinned.t == reference.t && length(pinned.reports) == length(reference.reports)
    for f in (:U, :V, :phi, :resource, :sigma_xx, :sigma_yy, :sigma_xy)
        a, b = getfield(pinned.state, f), getfield(reference.state, f)
        @test maximum(abs.(a .- b)) <= 1e-10 * max(maximum(abs, b), 1.0)
    end
    @test maximum(abs.(pinned.pressure .- reference.pressure)) <= 1e-9 * maximum(abs, reference.pressure)
end

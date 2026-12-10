# Audit of the sparse systems factorized by StructurePreservingPredictorCorrector.
#
#   julia -t 1 --project=benchmarks benchmarks/performance/linear_algebra_audit.jl \
#       --case=lid_driven_cavity --N=32 --steps=4 --results=outputs/performance/p0/audit.csv
#
# For a few accepted steps of a case, every matrix that the scheme factorizes
# is captured (saddle systems through `_saddle_solve`, resource systems through
# `_pc_resource_solve`), in call order. The capture wraps the two solve
# functions of the loaded tree for the duration of the audit only; the solve
# itself is the original `lu(K) \ rhs`. Then, per system and step:
#
# - dimension, nnz, UMFPACK fill (nnz of L and U), the numeric and symbolic
#   object sizes reported by UMFPACK and its peak memory (from its Info array),
#   the measured resident-memory increase of holding the factorization, and
#   the symbolic, numeric and solve times;
# - whether the matrix is identical to the one of the same role in the previous
#   step: same pattern, bitwise-equal values;
# - whether `lu!(F, K)` (reusing the symbolic analysis of another matrix of the
#   same pattern) returns a solution bitwise equal to that of `lu(K) \ rhs`.
#
# Options: case, N, steps (default 3), total_steps, blas_threads, tree, results,
# and `--name=value` case overrides.

include(joinpath(@__DIR__, "PerformanceHarness.jl"))
using .PerformanceHarness
using LinearAlgebra
using SparseArrays
using Printf

const HARNESS_OPTIONS = ("case", "N", "steps", "total_steps", "blas_threads", "tree", "results", "label")

const CAPTURED = Any[]

"""Wrap the two solve functions of the loaded EulerianFSI so that each call records its matrix."""
# The captured solves are always fresh factorizations (the audit studies the
# systems, not the reuse); trees with a factorization cache pass it and the
# role to the solves, whose signatures are matched here.
function install_capture!()
    E = solver_package()
    CBO = E.ClassifiedBoundaryOperators
    TI = E.TimeIntegrationIMEX
    cached = isdefined(CBO, :cached_sparse_solve)
    saddle_arguments = cached ? :((K::SparseMatrixCSC{Float64,Int}, rhs::AbstractVector{Float64}, cache, role::Symbol)) :
                                :((K::SparseMatrixCSC{Float64,Int}, rhs::AbstractVector{Float64}))
    resource_arguments = cached ? :((A, b::Float64, rhs::AbstractVector, cache, role::Symbol)) :
                                  :((A, b::Float64, rhs::AbstractVector))
    Core.eval(CBO, Expr(:function, Expr(:call, :_saddle_solve, saddle_arguments.args...), quote
        x = lu(K) \ rhs
        push!($CAPTURED, (role=:saddle, K=copy(K), rhs=copy(rhs), x=copy(x)))
        return x
    end))
    Core.eval(TI, Expr(:function, Expr(:call, :_pc_resource_solve, resource_arguments.args...), quote
        n = length(rhs)
        K = sparse(1.0I, n, n) - b * A
        x = lu(K) \ rhs
        push!($CAPTURED, (role=:resource, K=copy(K), rhs=copy(rhs), x=copy(x)))
        return x
    end))
    return nothing
end

bitwise_equal(a::AbstractArray{Float64}, b::AbstractArray{Float64}) =
    size(a) == size(b) && reinterpret(UInt64, vec(collect(a))) == reinterpret(UInt64, vec(collect(b)))
same_pattern(A::SparseMatrixCSC, B::SparseMatrixCSC) =
    size(A) == size(B) && A.colptr == B.colptr && A.rowval == B.rowval

# UMFPACK Info entries (0-based indices of umfpack.h).
const UMF_SIZE_OF_UNIT = 3
const UMF_SYMBOLIC_SIZE = 14
const UMF_SYMBOLIC_PEAK_MEMORY = 13
const UMF_NUMERIC_SIZE = 40
const UMF_PEAK_MEMORY = 41
const UMF_LNZ = 43
const UMF_UNZ = 44
info(F, k) = F.info[k + 1]

# The internal symbolic step takes an optional column ordering in recent
# SparseArrays versions.
const _UMF = SparseArrays.UMFPACK
_symbolic!(G) = applicable(_UMF.umfpack_symbolic!, G, nothing) ? _UMF.umfpack_symbolic!(G, nothing) :
                                                                  _UMF.umfpack_symbolic!(G)

function measure(K::SparseMatrixCSC{Float64,Int}, rhs::Vector{Float64})
    GC.gc()
    rss0 = process_memory().rss_mib
    t_total = @elapsed F = lu(K)
    GC.gc()
    rss1 = process_memory().rss_mib
    unit = info(F, UMF_SIZE_OF_UNIT)
    t_solve = @elapsed x = F \ rhs
    # Symbolic-only time on a fresh factorization object.
    G = SparseArrays.UMFPACK.UmfpackLU(K)
    t_symbolic = @elapsed _symbolic!(G)
    t_numeric = @elapsed SparseArrays.UMFPACK.umfpack_numeric!(G)
    return (
        F=F, x=x,
        n=size(K, 1), nnz=nnz(K),
        lnz=info(F, UMF_LNZ), unz=info(F, UMF_UNZ),
        numeric_mib=info(F, UMF_NUMERIC_SIZE) * unit / 2^20,
        symbolic_mib=info(F, UMF_SYMBOLIC_SIZE) * unit / 2^20,
        umfpack_peak_mib=info(F, UMF_PEAK_MEMORY) * unit / 2^20,
        measured_rss_increase_mib=rss1 - rss0,
        lu_seconds=t_total, symbolic_seconds=t_symbolic, numeric_seconds=t_numeric, solve_seconds=t_solve,
    )
end

function main(args)
    options, overrides = parse_options(args, HARNESS_OPTIONS)
    case = option(options, "case", "lid_driven_cavity")
    N = option(options, "N", 32)
    steps = option(options, "steps", 3)
    tree = harness_tree(options)
    configure_threads!(options)
    sim, T_end = build_case(case, N; total_steps=option(options, "total_steps", 1024), overrides=overrides)
    install_capture!()
    empty!(CAPTURED)
    per_step = Vector{Vector{Any}}()
    Base.invokelatest() do
        run_steps!(sim, T_end, steps; on_step=(s, r, dt) -> (push!(per_step, copy(CAPTURED)); empty!(CAPTURED)))
    end
    results = get(options, "results", "")
    previous = Dict{Tuple{Symbol,Int},Any}()
    for (step, calls) in enumerate(per_step)
        role_index = Dict{Symbol,Int}()
        for c in calls
            k = role_index[c.role] = get(role_index, c.role, 0) + 1
            m = measure(c.K, c.rhs)
            # The audit's own fresh factorization must reproduce the solver's solution bitwise.
            reproducible = bitwise_equal(m.x, c.x)
            prev = get(previous, (c.role, k), nothing)
            pattern_same = prev === nothing ? missing : same_pattern(prev.K, c.K)
            values_same = prev === nothing ? missing : (pattern_same && bitwise_equal(prev.K.nzval, c.K.nzval))
            # Symbolic reuse: refactorize this matrix into a copy of the previous
            # factorization object (same pattern), never into one still in use.
            reuse_bitwise = missing
            reuse_max_rel = missing
            if prev !== nothing && pattern_same
                G = lu(prev.K)
                lu!(G, c.K; reuse_symbolic=true)
                y = G \ c.rhs
                reuse_bitwise = bitwise_equal(y, c.x)
                reuse_max_rel = maximum(abs.(y .- c.x)) / max(maximum(abs, c.x), floatmin())
            end
            previous[(c.role, k)] = c
            row = (; label=option(options, "label", ""), case=case, N=N, step=step, role=String(c.role), call=k,
                   n=m.n, nnz=m.nnz, lnz=m.lnz, unz=m.unz, fill_ratio=(m.lnz + m.unz) / m.nnz,
                   numeric_mib=m.numeric_mib, symbolic_mib=m.symbolic_mib, umfpack_peak_mib=m.umfpack_peak_mib,
                   measured_rss_increase_mib=m.measured_rss_increase_mib,
                   lu_seconds=m.lu_seconds, symbolic_seconds=m.symbolic_seconds,
                   numeric_seconds=m.numeric_seconds, solve_seconds=m.solve_seconds,
                   fresh_solution_reproducible=reproducible,
                   pattern_same_as_previous_step=pattern_same, values_bitwise_same_as_previous_step=values_same,
                   symbolic_reuse_bitwise=reuse_bitwise, symbolic_reuse_max_rel=reuse_max_rel,
                   provenance_row(tree)...)
            @printf("step %d %-8s #%d n=%d nnz=%d fill=%.1f num=%.1f MiB lu=%.4fs (sym %.4f num %.4f) solve=%.4fs  pattern=%s values=%s reuse_bitwise=%s\n",
                    step, c.role, k, m.n, m.nnz, row.fill_ratio, m.numeric_mib, m.lu_seconds, m.symbolic_seconds,
                    m.numeric_seconds, m.solve_seconds, pattern_same, values_same, reuse_bitwise)
            isempty(results) || write_csv_row(abspath(results), row)
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    load_benchmarks!(harness_tree(first(parse_options(ARGS, HARNESS_OPTIONS))))
    Base.invokelatest(main, ARGS)
end

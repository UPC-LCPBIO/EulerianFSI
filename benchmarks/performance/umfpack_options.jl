# UMFPACK control settings on the saddle systems of a case.
#
#   julia -t 1 --project=benchmarks benchmarks/performance/umfpack_options.jl \
#       --case=lid_driven_cavity --N=64 --results=outputs/performance/umfpack_options.csv
#
# The predictor saddle matrix of the second accepted step is captured (as in
# linear_algebra_audit.jl) and factorized with several UMFPACK strategies and
# orderings. For each setting the script records the factorization time
# (minimum of `repeats`), the fill and numeric size, the relative residual of
# the solution and its largest difference from the solution with the default
# setting. A setting other than the default changes the pivot sequence and
# therefore the rounding of the solution: it is a class-2 change at best.

include(joinpath(@__DIR__, "PerformanceHarness.jl"))
using .PerformanceHarness
using LinearAlgebra
using SparseArrays
using Printf

const HARNESS_OPTIONS = ("case", "N", "repeats", "blas_threads", "tree", "results", "label")
const UMF = SparseArrays.UMFPACK

# UMFPACK Control and Info entries and values (0-based indices of umfpack.h;
# the constants of SparseArrays are not public).
const STRATEGY, ORDERING = 5, 10
const STRATEGY_UNSYMMETRIC, STRATEGY_SYMMETRIC = 1, 3
const ORDERING_AMD, ORDERING_METIS, ORDERING_BEST = 1, 3, 4
const SIZE_OF_UNIT, NUMERIC_SIZE, LNZ, UNZ = 3, 40, 43, 44
const STRATEGY_USED, ORDERING_USED = 18, 19
const FLOPS, MAX_FRONT_NROWS, MAX_FRONT_NCOLS = 42, 49, 50
const NDENSE_ROW, NDENSE_COL = 8, 10
const CAPTURED = Any[]

function install_capture!()
    CBO = solver_package().ClassifiedBoundaryOperators
    # Capture every saddle matrix; the solve itself is unchanged.
    if isdefined(CBO, :cached_sparse_solve)
        Core.eval(CBO, quote
            function _saddle_solve(K::SparseMatrixCSC{Float64,Int}, rhs::AbstractVector{Float64}, cache, role::Symbol)
                push!($CAPTURED, (role=role, K=copy(K), rhs=copy(rhs)))
                return cached_sparse_solve(cache, role, K, rhs)
            end
        end)
    else
        Core.eval(CBO, quote
            function _saddle_solve(K::SparseMatrixCSC{Float64,Int}, rhs::AbstractVector{Float64})
                push!($CAPTURED, (role=:saddle, K=copy(K), rhs=copy(rhs)))
                return lu(K) \ rhs
            end
        end)
    end
end

function settings()
    base = UMF.get_umfpack_control(Float64, Int)
    variant(pairs...) = (c = copy(base); for (k, v) in pairs; c[k + 1] = v; end; c)
    return [
        "default" => copy(base),
        "unsymmetric" => variant(STRATEGY => STRATEGY_UNSYMMETRIC),
        "symmetric" => variant(STRATEGY => STRATEGY_SYMMETRIC),
        "amd" => variant(ORDERING => ORDERING_AMD),
        "metis" => variant(ORDERING => ORDERING_METIS),
        "best" => variant(ORDERING => ORDERING_BEST),
        "symmetric_amd" => variant(STRATEGY => STRATEGY_SYMMETRIC,
                                   ORDERING => ORDERING_AMD),
        "symmetric_metis" => variant(STRATEGY => STRATEGY_SYMMETRIC,
                                     ORDERING => ORDERING_METIS),
    ]
end

function main(args)
    options, overrides = parse_options(args, HARNESS_OPTIONS)
    case = option(options, "case", "lid_driven_cavity")
    N = option(options, "N", 64)
    repeats = option(options, "repeats", 3)
    tree = harness_tree(options)
    configure_threads!(options)
    sim, T_end = build_case(case, N; overrides=overrides)
    install_capture!()
    Base.invokelatest() do
        run_steps!(sim, T_end, 2)
    end
    saddles = [c for c in CAPTURED if c.role in (:saddle, :predictor, :corrector)]
    c = saddles[end - 1]
    K, rhs = c.K, c.rhs
    reference = lu(K) \ rhs
    for (name, control) in settings()
        F = try
            lu(K; control=control)
        catch err
            @printf("%-16s failed: %s\n", name, sprint(showerror, err))
            continue
        end
        t = minimum(@elapsed(lu(K; control=control)) for _ in 1:repeats)
        x = F \ rhs
        residual = norm(K * x - rhs) / norm(rhs)
        difference = maximum(abs.(x .- reference)) / maximum(abs, reference)
        unit = F.info[SIZE_OF_UNIT + 1]
        numeric_mib = F.info[NUMERIC_SIZE + 1] * unit / 2^20
        lnz, unz = F.info[LNZ + 1], F.info[UNZ + 1]
        strategy, ordering = F.info[STRATEGY_USED + 1], F.info[ORDERING_USED + 1]
        flops = F.info[FLOPS + 1]
        front = (F.info[MAX_FRONT_NROWS + 1], F.info[MAX_FRONT_NCOLS + 1])
        dense = (F.info[NDENSE_ROW + 1], F.info[NDENSE_COL + 1])
        @printf("%-16s lu %.4f s  fill %.1f  numeric %.1f MiB  %.2e flops  front %dx%d  dense rows/cols %d/%d  residual %.2e  difference %.2e  (strategy %d, ordering %d)\n",
                name, t, (lnz + unz) / nnz(K), numeric_mib, flops, front..., dense..., residual, difference, strategy, ordering)
        results = get(options, "results", "")
        isempty(results) || write_csv_row(abspath(results), (; label=option(options, "label", ""), case=case, N=N,
            setting=name, n=size(K, 1), nnz=nnz(K), lu_seconds=t, fill_ratio=(lnz + unz) / nnz(K),
            numeric_mib=numeric_mib, relative_residual=residual, max_rel_difference=difference,
            flops=flops, max_front_rows=front[1], max_front_columns=front[2], dense_rows=dense[1], dense_columns=dense[2],
            strategy_used=strategy, ordering_used=ordering, provenance_row(tree)...))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    load_benchmarks!(harness_tree(first(parse_options(ARGS, HARNESS_OPTIONS))))
    Base.invokelatest(main, ARGS)
end

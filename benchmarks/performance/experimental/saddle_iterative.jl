# Experimental: preconditioned Krylov solution of the saddle-point systems of
# the predictor-corrector, compared with the sparse direct solution. Nothing
# here is used by the solver.
#
#   julia -t 1 --project=benchmarks benchmarks/performance/experimental/saddle_iterative.jl \
#       --case=lid_driven_cavity --N=64 --results=outputs/performance/saddle_iterative.csv
#
# Symmetric form. The momentum row `(I - bL) u + gamma H p = r` is multiplied
# by the velocity mass `M`. With `M H = -D' W` (checked) and `q = -gamma W p`
# the system becomes
#
#     [K  D'] [u]   [M r]
#     [D  0 ] [q] = [ g ],     K = M - b M L,
#
# symmetric when `M L` is (checked), with `K` positive definite when `M L` is
# negative semidefinite (not checked here; MINRES with a positive definite
# preconditioner breaks down visibly otherwise). On a domain without pressure
# faces `D' (W 1) = 0`: the system is singular with the null vector
# `(0, W 1)`, consistent for compatible `g`, and the gauge `<1, p>_W = 0` is
# `sum(q) = 0`, imposed after the solve by adding a multiple of `W 1` to `q`.
#
# Preconditioner (block diagonal, symmetric positive definite):
#   P = diag(AMG(K), S^{-1}), one V-cycle of AMG with symmetric Gauss-Seidel
#   smoothing for K, and for the Schur complement S = D K^{-1} D' either
#   --schur=simple: AMG(D diag(K)^{-1} D'), or
#   --schur=cc (Cahouet-Chabard): AMG(D M^{-1} D')^{-1} + b diag(nu_K W_K),
#   (both + a small shift on a closed domain). The weight of the viscous part
#   was chosen by comparison (`cc_inverse`, with nu_K / W_K, is far worse).
# The symmetry of the V-cycles is checked (`x' P^{-1} y` against
# `y' P^{-1} x`). MINRES (implemented below, Elman-Silvester-Wathen) is used
# with it; GMRES (IterativeSolvers) with the same preconditioner is the
# nonsymmetric-safe comparison.
#
# Reported per tolerance: iterations, time, the momentum residual of the
# original system scaled by `|r| + |(I - bL) u| + gamma |H p|` (all in the
# M-norm), the divergence defect `max |D u - g|` scaled by `max (|D| |u|)`,
# the same two quantities for the direct solution, and the difference from
# the direct solution.

include(joinpath(@__DIR__, "..", "PerformanceHarness.jl"))
using .PerformanceHarness
using LinearAlgebra
using SparseArrays
using Printf

const HARNESS_OPTIONS = ("case", "N", "step", "tolerances", "diagnose", "schur", "blas_threads", "tree", "results", "label")
const CAPTURED = Any[]
const LAST_VISCOSITY = Ref{Any}(nothing)

function install_capture!()
    CBO = solver_package().ClassifiedBoundaryOperators
    Core.eval(CBO, quote
        # The viscosity of the last viscous operator requested (that of the
        # next saddle system: L(phi~) is requested just before the predictor).
        function memoized_viscous_operator(memo::ViscousOperatorMemo, ops::ClassifiedMACOperators, nu::AbstractArray{Float64})
            $LAST_VISCOSITY[] = copy(vec(nu))
            return build_classified_viscous_operator(ops, nu)
        end
        function memoized_viscous_operator(::Nothing, ops::ClassifiedMACOperators, nu::AbstractArray)
            $LAST_VISCOSITY[] = copy(vec(nu))
            return build_classified_viscous_operator(ops, nu)
        end
        function _assembled_saddle_solve(build, ops, L, b, gamma, gauged::Bool, rhs, cache, role::Symbol)
            push!($CAPTURED, (ops=ops, L=copy(L), b=b, gamma=gamma, gauged=gauged, rhs=copy(rhs), role=role,
                              nu=$LAST_VISCOSITY[]))
            return _saddle_solve(build(ops, L, b, gamma), rhs, nothing, role)
        end
    end)
end

# Preconditioned MINRES (Elman, Silvester and Wathen, Algorithm 2.4) for a
# symmetric A and a symmetric positive definite preconditioner `apply!(z, v)`
# (z = P^{-1} v). Stops when the P^{-1}-norm of the residual has decreased by
# `tol`. Returns the solution, the iterations and the residual history.
function pminres(A, rhs, apply!; tol=1e-10, maxiter=2000)
    n = length(rhs)
    x = zeros(n)
    v_prev = zeros(n)
    v = copy(rhs)
    z = similar(v)
    apply!(z, v)
    gamma_prev, gamma = 1.0, sqrt(dot(z, v))
    eta = gamma
    eta0 = gamma
    c_prev, c, s_prev, s = 1.0, 1.0, 0.0, 0.0
    w_prev, w = zeros(n), zeros(n)
    Az = similar(v)
    v_next, z_next, w_next = similar(v), similar(v), similar(v)
    history = Float64[]
    iterations = 0
    for j in 1:maxiter
        iterations = j
        z ./= gamma
        mul!(Az, A, z)
        delta = dot(Az, z)
        @. v_next = Az - (delta / gamma) * v - (gamma / gamma_prev) * v_prev
        apply!(z_next, v_next)
        gamma_next = sqrt(max(dot(z_next, v_next), 0.0))
        alpha0 = c * delta - c_prev * s * gamma
        alpha1 = sqrt(alpha0^2 + gamma_next^2)
        alpha2 = s * delta + c_prev * c * gamma
        alpha3 = s_prev * gamma
        c_next, s_next = alpha0 / alpha1, gamma_next / alpha1
        @. w_next = (z - alpha3 * w_prev - alpha2 * w) / alpha1
        @. x += (c_next * eta) * w_next
        eta = -s_next * eta
        push!(history, abs(eta) / eta0)
        (abs(eta) <= tol * eta0 || gamma_next == 0) && break
        v_prev, v, v_next = v, v_next, v_prev
        z, z_next = z_next, z
        w_prev, w, w_next = w, w_next, w_prev
        gamma_prev, gamma = gamma, gamma_next
        c_prev, c, s_prev, s = c, c_next, s, s_next
    end
    return x, iterations, history
end

struct BlockPreconditioner{A,B}
    nu::Int
    K::A
    S::B
end

function apply_preconditioner!(z, P::BlockPreconditioner, v)
    nu = P.nu
    zu = view(z, 1:nu)
    zq = view(z, nu + 1:length(z))
    zu .= P.K \ v[1:nu]
    zq .= P.S \ v[nu + 1:end]
    return z
end
struct CahouetChabard{L}
    laplacian::L
    weight::Vector{Float64}
end
Base.:\(C::CahouetChabard, v) = (C.laplacian \ v) .+ C.weight .* v

LinearAlgebra.ldiv!(z, P::BlockPreconditioner, v) = apply_preconditioner!(z, P, v)
LinearAlgebra.ldiv!(P::BlockPreconditioner, v) = (z = similar(v); apply_preconditioner!(z, P, v); copyto!(v, z))
Base.:\(P::BlockPreconditioner, v) = apply_preconditioner!(similar(v), P, v)

relative(a, b) = maximum(abs.(a .- b)) / max(maximum(abs, b), floatmin())

function study(c, tolerances, options, case, N, tree)
    AMG = solver_package().Projection.AlgebraicMultigrid
    IS = solver_package().Projection.IterativeSolvers
    ops, L, b, gamma = c.ops, c.L, c.b, c.gamma
    nu, nc = ops.nfree, length(ops.cell_volume)
    M = spdiagm(0 => ops.velocity_mass)
    W = ops.cell_volume
    r = c.rhs[1:nu]
    g = c.rhs[nu + 1:nu + nc]

    # Structure checks.
    identity_defect = norm(M * ops.H + transpose(ops.D) * spdiagm(0 => W), Inf) / norm(M * ops.H, Inf)
    K = M - b * (M * L)
    symmetry_defect = norm(K - transpose(K), Inf) / norm(K, Inf)
    K = (K + transpose(K)) / 2          # symmetric part (the defect above is reported)
    D = ops.D
    A = [K transpose(D); D spzeros(nc, nc)]
    rhs = vcat(M * r, g)

    # Direct reference (the system of the solver).
    t_direct = @elapsed begin
        Kd = c.gauged ? solver_package().ClassifiedBoundaryOperators.build_classified_gauged_saddle_matrix(ops, L, b, gamma) :
                        solver_package().ClassifiedBoundaryOperators.build_classified_saddle_matrix(ops, L, b, gamma)
        F = lu(Kd)
    end
    x_direct = F \ c.rhs
    u_direct, p_direct = x_direct[1:nu], x_direct[nu + 1:nu + nc]

    # Preconditioner.
    t_setup = @elapsed begin
        mlK = AMG.ruge_stuben(K)
        schur = string(option(options, "schur", "simple"))
        Sd = schur == "simple" ? D * spdiagm(0 => 1 ./ diag(K)) * transpose(D) :
                                 D * spdiagm(0 => 1 ./ ops.velocity_mass) * transpose(D)
        if c.gauged
            Sd = Sd + (1e-10 * sum(diag(Sd)) / nc) * I
        end
        mlS = AMG.ruge_stuben(Sd)
        S_inverse = if schur == "simple"
            AMG.aspreconditioner(mlS)
        else
            # Cahouet-Chabard: S^{-1} ~ (D M^{-1} D')^{-1} + b diag(nu_K w_K) (scale
            # "cc") or b diag(nu_K / w_K) (scale "cc_inverse"), checked empirically.
            weight = schur == "cc" ? b .* c.nu .* W : b .* c.nu ./ W
            CahouetChabard(AMG.aspreconditioner(mlS), weight)
        end
        P = BlockPreconditioner(nu, AMG.aspreconditioner(mlK), S_inverse)
    end
    # Symmetry of the preconditioner.
    xs, ys = randn(nu + nc), randn(nu + nc)
    Px, Py = P \ xs, P \ ys
    preconditioner_symmetry = abs(dot(ys, Px) - dot(xs, Py)) / abs(dot(ys, Px))
    positive = dot(xs, Px) > 0 && dot(ys, Py) > 0
    amg_nnz = sum(nnz(l.A) + nnz(l.P) + nnz(l.R) for l in mlK.levels; init=0) +
              sum(nnz(l.A) + nnz(l.P) + nnz(l.R) for l in mlS.levels; init=0)
    lu_nnz = F.info[44] + F.info[45]        # LNZ, UNZ (1-based Info)

    # Quality of a solution of the original system.
    function quality(u, p)
        momentum = (u .- b .* (L * u)) .+ gamma .* (ops.H * p) .- r
        mnorm(v) = sqrt(dot(v, ops.velocity_mass .* v))
        scale = mnorm(r) + mnorm(u .- b .* (L * u)) + gamma * mnorm(ops.H * p)
        divergence = maximum(abs.(D * u .- g)) / max(maximum(abs.(abs.(D) * abs.(u))), floatmin())
        return mnorm(momentum) / scale, divergence
    end
    direct_quality = quality(u_direct, p_direct)

    if option(options, "diagnose", false)
        # Which block limits the convergence: the AMG cycle on K alone
        # (preconditioned CG), and MINRES with an exact K block.
        IS2 = solver_package().Projection.IterativeSolvers
        _, hK = IS2.cg(K, M * r; Pl=AMG.aspreconditioner(mlK), reltol=1e-10, maxiter=1000, log=true)
        FK = lu(K)
        exactK = BlockPreconditioner(nu, FK, AMG.aspreconditioner(mlS))
        _, itK, _ = pminres(A, rhs, (z, v) -> apply_preconditioner!(z, exactK, v); tol=1e-10)
        FS = lu(Sd)
        exactS = BlockPreconditioner(nu, AMG.aspreconditioner(mlK), FS)
        _, itS, _ = pminres(A, rhs, (z, v) -> apply_preconditioner!(z, exactS, v); tol=1e-10)
        exactKS = BlockPreconditioner(nu, FK, FS)
        _, itKS, _ = pminres(A, rhs, (z, v) -> apply_preconditioner!(z, exactKS, v); tol=1e-10)
        @printf("  diagnosis (tol 1e-10): CG on K with AMG %d iterations; MINRES with exact K %d, with exact S %d, with both %d\n",
                hK.iters, itK, itS, itKS)
    end
    rows = []
    @printf("%s N=%d role=%s gauged=%s n=%d: M H + D'W defect %.1e, K symmetry defect %.1e, preconditioner symmetry %.1e (positive %s)\n",
            case, N, c.role, c.gauged, nu + nc, identity_defect, symmetry_defect, preconditioner_symmetry, positive)
    @printf("  direct: %.4f s, LU nnz %.3e, momentum %.2e, divergence %.2e; AMG setup %.4f s, hierarchy nnz %.3e\n",
            t_direct, lu_nnz, direct_quality..., t_setup, amg_nnz)
    for tol in tolerances
        for method in (:minres, :gmres)
            local x, iterations
            t_solve = @elapsed if method === :minres
                x, iterations, _ = pminres(A, rhs, (z, v) -> apply_preconditioner!(z, P, v); tol=tol)
            else
                x, history = IS.gmres(A, rhs; Pl=P, reltol=tol, restart=200, maxiter=2000, log=true)
                iterations = history.iters
            end
            u = x[1:nu]
            q = x[nu + 1:end]
            if c.gauged
                q = q .- (sum(q) / sum(W)) .* W
            end
            p = -q ./ (gamma .* W)
            momentum, divergence = quality(u, p)
            du, dp = relative(u, u_direct), relative(p, p_direct)
            @printf("  %-6s tol %.0e: %4d iterations, %.4f s (+ setup), momentum %.2e, divergence %.2e, |u - u_direct| %.1e, |p - p_direct| %.1e\n",
                    method, tol, iterations, t_solve, momentum, divergence, du, dp)
            push!(rows, (; label=option(options, "label", ""), case=case, N=N, role=string(c.role), gauged=c.gauged,
                         unknowns=nu + nc, b=b, schur=string(option(options, "schur", "simple")), method=string(method), tolerance=tol, iterations=iterations,
                         solve_seconds=t_solve, setup_seconds=t_setup, direct_seconds=t_direct,
                         momentum_residual=momentum, divergence_defect=divergence,
                         direct_momentum_residual=direct_quality[1], direct_divergence_defect=direct_quality[2],
                         u_difference=du, p_difference=dp, lu_nnz=lu_nnz, amg_nnz=amg_nnz,
                         identity_defect=identity_defect, symmetry_defect=symmetry_defect,
                         preconditioner_symmetry=preconditioner_symmetry, provenance_row(tree)...))
        end
    end
    return rows
end

function main(args)
    options, overrides = parse_options(args, HARNESS_OPTIONS)
    case = option(options, "case", "lid_driven_cavity")
    N = option(options, "N", 32)
    step = option(options, "step", 2)
    tolerances = parse.(Float64, split(string(option(options, "tolerances", "1e-6,1e-8,1e-10")), ","))
    tree = harness_tree(options)
    configure_threads!(options)
    sim, T_end = build_case(case, N; overrides=overrides)
    install_capture!()
    Base.invokelatest() do
        run_steps!(sim, T_end, step)
    end
    saddles = [c for c in CAPTURED if c.role in (:predictor, :corrector)]
    c = saddles[2 * step - 1]          # the predictor of the last step
    # The first study compiles; the second is the one reported.
    redirect_stdout(devnull) do
        Base.invokelatest(study, c, tolerances[1:1], options, case, N, tree)
    end
    rows = Base.invokelatest(study, c, tolerances, options, case, N, tree)
    results = get(options, "results", "")
    isempty(results) || foreach(row -> write_csv_row(abspath(results), row), rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    load_benchmarks!(harness_tree(first(parse_options(ARGS, HARNESS_OPTIONS))))
    Base.invokelatest(main, ARGS)
end

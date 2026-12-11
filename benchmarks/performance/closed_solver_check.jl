# Checks of the pinned closed-domain solve on runs of the lid-driven cavity
# driver (benchmarks/lid_driven_cavity/run.jl --mode=run), one run with each
# closed_saddle_solver.
#
#   # Compare the time series and the field snapshots of two runs. Both must
#   # be complete runs (manifest status "completed") of the same parameters,
#   # with the same final time, steps, series rows and times, snapshots and
#   # fields; otherwise, or with nonfinite values in one run only, the
#   # script lists the problems and exits with status 1:
#   julia --project=benchmarks benchmarks/performance/closed_solver_check.jl --mode=compare \
#       --a=<run directory, bordered> --b=<run directory, pinned> [--results=file.csv --label=name]
#
#   # Solve the predictor and corrector saddle systems assembled at the stored
#   # states of a run with both solvers and report residuals and differences:
#   julia -t 1 --project=benchmarks benchmarks/performance/closed_solver_check.jl --mode=solves \
#       --run=<run directory> [--results=file.csv --label=name] [case parameters, e.g. --N=64]
#
# The `solves` mode assembles the saddle matrices of the scheme at each
# snapshot (the viscous operator of the snapshot's phase, the step `last_dt`
# of the series row at the snapshot time) and solves them with test data:
# the snapshot's velocity as momentum data and compatible divergence data
# g = 0. It measures the solvers on the production matrices, not the scheme's
# own right-hand sides.

include(joinpath(@__DIR__, "..", "lid_driven_cavity", "run.jl"))
using .LidDrivenCavityBenchmark
using LinearAlgebra
using SparseArrays
using Printf
using DelimitedFiles
using TOML

const U = BenchmarkUtilities
const E = LidDrivenCavityBenchmark.EulerianFSI

function options(args)
    named = Dict{String,String}()
    rest = String[]
    for a in args
        m = match(r"^--(mode|a|b|run|results|label)=(.*)$", a)
        m === nothing ? push!(rest, a) : (named[m.captures[1]] = m.captures[2])
    end
    return named, rest
end

function write_row(path, row::NamedTuple)
    isempty(path) && return
    mkpath(dirname(abspath(path)))
    fresh = !isfile(path)
    open(path, "a") do io
        fresh && println(io, join(string.(keys(row)), ","))
        println(io, join([x isa AbstractFloat ? @sprintf("%.6e", x) : string(x) for x in values(row)], ","))
    end
end

read_series(dir) = readdlm(joinpath(dir, "series.csv"), ',', Any; header=true)

relative(a, b, scale) = scale > 0 ? abs(a - b) / scale : (a == b ? 0.0 : Inf)

# Values of two runs at the same positions: the largest difference relative
# to the largest magnitude, over the positions where both are finite, and the
# number of positions where one is finite and the other is not, or both are
# nonfinite but differ (NaN against Inf, or Inf of the other sign).
function finite_difference(x::AbstractArray, y::AbstractArray)
    mismatches = 0
    worst = 0.0
    scale = 0.0
    for (u, v) in zip(x, y)
        if isfinite(u) && isfinite(v)
            scale = max(scale, abs(u), abs(v))
        elseif isfinite(u) != isfinite(v) || !isequal(u, v)
            mismatches += 1
        end
    end
    for (u, v) in zip(x, y)
        isfinite(u) && isfinite(v) || continue
        worst = max(worst, scale > 0 ? abs(u - v) / scale : (u == v ? 0.0 : Inf))
    end
    return worst, mismatches
end

read_manifest(dir) = isfile(joinpath(dir, "manifest.toml")) ? TOML.parsefile(joinpath(dir, "manifest.toml")) : nothing

# Structural checks of the two runs: complete runs of the same case and
# parameters (the output directory aside), ending at the same time after the
# same number of steps. Solver options and thread counts may differ and are
# reported.
function check_manifests!(problems, a, b)
    ma, mb = read_manifest(a), read_manifest(b)
    for (name, m) in (("a", ma), ("b", mb))
        m === nothing && push!(problems, "run $name has no manifest.toml (incomplete run?)")
    end
    (ma === nothing || mb === nothing) && return
    # The parameter hash covers the output directory, a parameter of the
    # drivers, so the parameters are compared one by one without it.
    for key in ("case", "case_version")
        get(ma, key, nothing) == get(mb, key, nothing) ||
            push!(problems, "$key differs: $(get(ma, key, nothing)) / $(get(mb, key, nothing))")
    end
    pa = filter(kv -> kv.first != "output_directory", get(ma, "parameters", Dict()))
    pb = filter(kv -> kv.first != "output_directory", get(mb, "parameters", Dict()))
    for key in sort(collect(union(keys(pa), keys(pb))))
        isequal(get(pa, key, nothing), get(pb, key, nothing)) ||
            push!(problems, "parameter $key differs: $(get(pa, key, nothing)) / $(get(pb, key, nothing))")
    end
    sa, sb = get(ma, "summary", Dict()), get(mb, "summary", Dict())
    for (name, summary) in (("a", sa), ("b", sb))
        get(summary, "status", "") == "completed" ||
            push!(problems, "run $name did not complete: status $(get(summary, "status", "missing")) $(get(summary, "message", ""))")
    end
    for key in ("final_time", "steps", "rejections")
        isequal(get(sa, key, nothing), get(sb, key, nothing)) ||
            push!(problems, "summary $key differs: $(get(sa, key, nothing)) / $(get(sb, key, nothing))")
    end
    for (name, m) in (("a", ma), ("b", mb))
        prov = get(m, "provenance", Dict())
        options = get(prov, "solver_options", Dict())
        println("  run $name: solver options ", join(["$k=$v" for (k, v) in sort(collect(options))], ", "),
                "; julia_threads ", get(prov, "julia_threads", "?"), ", blas_threads ", get(prov, "blas_threads", "?"),
                "; final time ", get(get(m, "summary", Dict()), "final_time", "?"))
    end
    return
end

snapshot_indices(dir) = isdir(joinpath(dir, "snapshots")) ?
    Set(filter(f -> endswith(f, ".toml"), readdir(joinpath(dir, "snapshots")))) : Set{String}()

"""
    compare_runs(a, b, results, label) -> problems

Compare two runs of the driver: their manifests (see `check_manifests!`),
their series (same columns and rows, the same `time` in every row) and their
snapshots (the same snapshots, fields, shapes and times). Every structural
difference and every nonfinite mismatch is a problem; the differences of
finite values are reported. Returns the list of problems.
"""
function compare_runs(a, b, results, label)
    problems = String[]
    check_manifests!(problems, a, b)
    (A, header), (B, header_b) = read_series(a), read_series(b)
    names = vec(header)
    names == vec(header_b) || push!(problems, "the series have different columns")
    size(A, 1) == size(B, 1) || push!(problems, "the series have $(size(A, 1)) and $(size(B, 1)) rows")
    rows = min(size(A, 1), size(B, 1))
    @printf("series: %d rows (a %d, b %d)\n", rows, size(A, 1), size(B, 1))
    if names == vec(header_b)
        time_col = findfirst(==("time"), names)
        if time_col === nothing
            push!(problems, "the series have no time column")
        elseif !isequal(Float64.(A[1:rows, time_col]), Float64.(B[1:rows, time_col]))
            push!(problems, "the series rows are at different times")
        end
        for (j, name) in enumerate(names)
            x = Float64.(A[1:rows, j]); y = Float64.(B[1:rows, j])
            worst, mismatches = finite_difference(x, y)
            mismatches > 0 && push!(problems, "series column $name: $mismatches nonfinite mismatches")
            @printf("  %-38s max |a-b|/max|.| %.2e   nonfinite mismatches %d   final a %.6e  b %.6e\n",
                    name, worst, mismatches, x[end], y[end])
            write_row(results, (label=label, kind="series", name=String(name), time=NaN, max_relative_difference=worst,
                                nonfinite_mismatches=mismatches, final_a=x[end], final_b=y[end]))
        end
    end
    ia, ib = snapshot_indices(a), snapshot_indices(b)
    ia == ib || push!(problems, "snapshot sets differ: only in a $(sort(collect(setdiff(ia, ib)))), " *
                                "only in b $(sort(collect(setdiff(ib, ia))))")
    isempty(ia) && push!(problems, "run a has no snapshots")
    for index in sort(collect(intersect(ia, ib)))
        fa, ma = U.read_field_snapshot(joinpath(a, "snapshots", index))
        fb, mb = U.read_field_snapshot(joinpath(b, "snapshots", index))
        ta = haskey(ma, "time") ? U.float_from_bits(ma["time"]) : NaN
        tb = haskey(mb, "time") ? U.float_from_bits(mb["time"]) : NaN
        isequal(ta, tb) && isfinite(ta) || push!(problems, "snapshot $index: times $ta / $tb")
        keys(fa) == keys(fb) || push!(problems, "snapshot $index: fields $(sort(collect(keys(fa)))) / $(sort(collect(keys(fb))))")
        for name in sort(collect(intersect(keys(fa), keys(fb))))
            x, y = fa[name], fb[name]
            if size(x) != size(y)
                push!(problems, "snapshot $index field $name: shapes $(size(x)) / $(size(y))")
                continue
            end
            worst, mismatches = finite_difference(x, y)
            mismatches > 0 && push!(problems, "snapshot $index field $name: $mismatches nonfinite mismatches")
            @printf("  %s %-10s max |a-b|/max|.| %.2e   nonfinite mismatches %d\n", index, name, worst, mismatches)
            write_row(results, (label=label, kind="snapshot", name="$(index):$(name)", time=ta,
                                max_relative_difference=worst, nonfinite_mismatches=mismatches, final_a=NaN, final_b=NaN))
        end
    end
    if isempty(problems)
        println("STRUCTURE MATCHES: complete runs with the same parameters, rows, times, snapshots and fields")
    else
        println("STRUCTURE MISMATCH ($(length(problems)) problems):")
        foreach(q -> println("  - ", q), problems)
    end
    return problems
end

function check_solves(run, results, label, overrides)
    p = LidDrivenCavityBenchmark.lid_driven_cavity_parameters()
    U.apply_overrides!(p, overrides)
    sim, _ = LidDrivenCavityBenchmark.build_lid_driven_cavity(p)
    ops = sim.context.scheme_operators
    metrics = sim.metrics
    series, header = read_series(run)
    names = vec(header)
    time_col = findfirst(==("time"), names)
    dt_col = findfirst(==("last_dt"), names)
    W = ops.cell_volume
    absD = abs.(ops.D)
    for index in sort(filter(f -> endswith(f, ".toml"), readdir(joinpath(run, "snapshots"))))
        fields, meta = U.read_field_snapshot(joinpath(run, "snapshots", index))
        t = haskey(meta, "time") ? U.float_from_bits(meta["time"]) : NaN
        row = argmin(abs.(Float64.(series[:, time_col]) .- t))
        dt = Float64(series[row, dt_col])
        (isfinite(dt) && dt > 0) || continue
        nu = zeros(metrics.Nx, metrics.Ny)
        E.TransportConstitutive.viscosity_field!(nu, sim.context.models.viscosity, fields["phi"], metrics)
        L = E.ClassifiedBoundaryOperators.build_classified_viscous_operator(ops, nu)
        r = E.ClassifiedBoundaryOperators.classified_velocity_vector(ops, fields["U"], fields["V"])
        g = zeros(length(W))
        for (stage, b) in (("predictor", dt), ("corrector", dt / 2))
            bordered = E.ClassifiedBoundaryOperators.solve_classified_saddle(ops, L, b, dt, r, g)
            pinned = E.ClassifiedBoundaryOperators.solve_classified_saddle(ops, L, b, dt, r, g; closed_solver=:pinned)
            for (solver, x) in (("bordered", bordered), ("pinned", pinned))
                momentum = x.u .- b .* (L * x.u) .+ dt .* (ops.H * x.p) .- r
                scale_m = maximum(abs, r) + maximum(abs, x.u) + maximum(abs, b .* (L * x.u)) + maximum(abs, dt .* (ops.H * x.p))
                divergence_defect = maximum(abs, ops.D * x.u .- g) / maximum(absD * abs.(x.u))
                gauge = abs(sum(W .* x.p)) / sum(W .* abs.(x.p))
                difference_u = solver == "pinned" ? maximum(abs.(x.u .- bordered.u)) / maximum(abs, bordered.u) : 0.0
                difference_p = solver == "pinned" ? maximum(abs.(x.p .- bordered.p)) / maximum(abs, bordered.p) : 0.0
                @printf("  t=%.3f %-9s %-8s momentum %.2e  divergence %.2e  gauge %.2e  multiplier %.2e  diff u %.2e p %.2e\n",
                        t, stage, solver, maximum(abs, momentum) / scale_m, divergence_defect, gauge, abs(x.multiplier),
                        difference_u, difference_p)
                write_row(results, (label=label, N=metrics.Nx, time=t, dt=dt, stage=stage, solver=solver,
                                    momentum_residual=maximum(abs, momentum) / scale_m,
                                    divergence_defect=divergence_defect, gauge_defect=gauge,
                                    multiplier=abs(x.multiplier), difference_u=difference_u, difference_p=difference_p))
            end
        end
    end
end

function main(args)
    named, rest = options(args)
    mode = get(named, "mode", "compare")
    results = get(named, "results", "")
    label = get(named, "label", "")
    if mode == "compare"
        problems = compare_runs(named["a"], named["b"], results, label)
        isempty(problems) || exit(1)
    elseif mode == "solves"
        check_solves(named["run"], results, label, rest)
    else
        error("unknown mode $mode")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end

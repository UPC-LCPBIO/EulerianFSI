# Checks of the pinned closed-domain solve on runs of the lid-driven cavity
# driver (benchmarks/lid_driven_cavity/run.jl --mode=run), one run with each
# closed_saddle_solver.
#
#   # Compare the time series and the field snapshots of two runs:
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

function compare_runs(a, b, results, label)
    (A, header), (B, header_b) = read_series(a), read_series(b)
    vec(header) == vec(header_b) || error("the series have different columns")
    rows = min(size(A, 1), size(B, 1))
    @printf("series: %d rows (a %d, b %d)\n", rows, size(A, 1), size(B, 1))
    for (j, name) in enumerate(vec(header))
        x = Float64.(A[1:rows, j]); y = Float64.(B[1:rows, j])
        scale = maximum(abs, filter(isfinite, vcat(x, y)); init=0.0)
        worst = maximum((relative(x[i], y[i], scale) for i in 1:rows if isfinite(x[i]) && isfinite(y[i])); init=0.0)
        final = (x[end], y[end])
        @printf("  %-38s max |a-b|/max|.| %.2e   final a %.6e  b %.6e\n", name, worst, final...)
        write_row(results, (label=label, kind="series", name=String(name), time=NaN,
                            max_relative_difference=worst, final_a=final[1], final_b=final[2]))
    end
    for index in sort(filter(f -> endswith(f, ".toml"), readdir(joinpath(a, "snapshots"))))
        path_b = joinpath(b, "snapshots", index)
        isfile(path_b) || continue
        fa, ma = U.read_field_snapshot(joinpath(a, "snapshots", index))
        fb, _ = U.read_field_snapshot(path_b)
        t = haskey(ma, "time") ? U.float_from_bits(ma["time"]) : NaN
        for name in sort(collect(keys(fa)))
            x, y = fa[name], fb[name]
            scale = max(maximum(abs, x), maximum(abs, y))
            worst = scale > 0 ? maximum(abs.(x .- y)) / scale : 0.0
            @printf("  %s %-10s max |a-b|/max|.| %.2e\n", index, name, worst)
            write_row(results, (label=label, kind="snapshot", name="$(index):$(name)", time=t,
                                max_relative_difference=worst, final_a=NaN, final_b=NaN))
        end
    end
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
        compare_runs(named["a"], named["b"], results, label)
    elseif mode == "solves"
        check_solves(named["run"], results, label, rest)
    else
        error("unknown mode $mode")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end

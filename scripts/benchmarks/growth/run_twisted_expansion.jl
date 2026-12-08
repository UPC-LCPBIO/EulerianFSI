# Growth with a localized material twist (manufactured solution).
#
#   julia --project=scripts/benchmarks/growth scripts/benchmarks/growth/run_twisted_expansion.jl \
#         [--phase=uniform|graded] [--study=smoke|time|stiff] [--name=value ...]
#
# from the repository root. Every run writes a manifest and a table of errors
# and step statistics under `output_directory/phase-study`. The studies are
# described in `twisted_expansion_study!`. Observed ratios are computed from
# the measured errors; no rate is assumed.

include(joinpath(@__DIR__, "src", "GrowthBenchmarks.jl"))
using .GrowthBenchmarks
using EulerianFSI
using Printf

function option_from(args, name, default)
    for a in args
        startswith(a, "--$name=") && return String(split(a, "=", limit=2)[2])
    end
    return default
end

const STATS_COLUMNS = ["theta_min", "theta_max", "dt_lambda_max", "phase_defect", "complement_defect",
                       "mixture_defect", "resource_defect", "phi_min", "phi_max", "resource_min",
                       "constraint", "log_tensor_max"]

function main(args)
    p = twisted_expansion_parameters()
    p["phase"] = option_from(args, "phase", "uniform")
    twisted_expansion_study!(p, option_from(args, "study", "smoke"))
    apply_overrides!(p, args)
    tw = twisted_reference(p)
    directory = joinpath(repository_root(), p["output_directory"], "$(p["phase"])-$(p["study"])")
    mkpath(directory)
    write_run_manifest(joinpath(directory, "manifest.toml"), p)
    against_reference = p["study"] == "time"
    error_columns = against_reference ? ["phi", "psi", "resource", "U", "V", "pressure", "state"] :
        ["U", "V", "phi", "resource", "B", "elastic_stress", "pressure", "outlet", "outlet_modes", "state"]
    columns = vcat(["N", "steps", "dt", "status", "rejections", "wall_seconds", "force_evaluations",
                    "initial_constraint", "projection_change_max"], error_columns,
                   ["state_ratio", "pressure_ratio"], STATS_COLUMNS,
                   against_reference ? ["reference_substeps", "reference_change"] : String[])
    rows = []
    for N in Int.(p["grids"])
        reference_state, reference_change = nothing, NaN
        if against_reference
            sim0, _ = build_twisted_expansion(p, tw; N=N, steps=Int(p["step_counts"][1]))
            z0 = semidiscrete_state(sim0)
            nsub = p["reference_substeps"]
            elapsed = @elapsed begin
                reference_state = semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=nsub)
                coarse = semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=nsub ÷ 2)
            end
            reference_change = maximum(maximum(abs, getfield(reference_state, f) .- getfield(coarse, f))
                                       for f in fieldnames(SemidiscreteState))
            @printf("N = %d: semi-discrete reference with %d substeps, change against %d: %.3e (%.1f s)\n",
                    N, nsub, nsub ÷ 2, reference_change, elapsed)
        end
        for steps in Int.(p["step_counts"])
            sim, init = build_twisted_expansion(p, tw; N=N, steps=steps)
            result = run_fixed_steps!(sim, p["T"])
            errors = if result.status !== :completed
                NamedTuple{Tuple(Symbol.(error_columns))}(ntuple(_ -> NaN, length(error_columns)))
            elseif against_reference
                semidiscrete_errors(sim, reference_state)
            else
                twisted_expansion_errors(sim, tw, p)
            end
            row = Dict{String,Any}("N" => N, "steps" => steps, "dt" => p["T"] / steps,
                                   "status" => String(result.status), "rejections" => result.rejections,
                                   "wall_seconds" => result.wall_seconds,
                                   "force_evaluations" => sim.context.models.body_force.evaluations,
                                   "initial_constraint" => init.constraint_linf,
                                   "projection_change_max" => init.projection_change_max,
                                   "reference_substeps" => p["reference_substeps"],
                                   "reference_change" => reference_change)
            for c in error_columns
                row[c] = getfield(errors, Symbol(c))
            end
            for c in STATS_COLUMNS
                row[c] = result.stats[c]
            end
            push!(rows, row)
            @printf("N = %3d  steps = %4d  %-9s  state = %.3e  pressure = %.3e  theta in [%.3f, %.3f]  projection %.1e  (%.1f s)\n",
                    N, steps, result.status, row["state"], row["pressure"], row["theta_min"], row["theta_max"],
                    row["projection_change_max"], result.wall_seconds)
            isempty(result.message) || println("    ", result.message)
            against_reference || @printf("    U %.3e  V %.3e  phi %.3e  c %.3e  B %.3e  elastic %.3e  outlet %.3e (modes %.3e)\n",
                                         row["U"], row["V"], row["phi"], row["resource"], row["B"],
                                         row["elastic_stress"], row["outlet"], row["outlet_modes"])
        end
    end
    for key in ("state", "pressure")
        for k in eachindex(rows)
            rows[k]["$(key)_ratio"] = k == 1 ? NaN : rows[k - 1][key] / rows[k][key]
        end
    end
    table = CSVTable(joinpath(directory, "errors.csv"), columns)
    foreach(r -> write_row!(table, r), rows)
    close_table!(table)
    for r in rows[2:end]
        @printf("  N = %3d  steps = %4d  state ratio %.3f  pressure ratio %.3f\n",
                r["N"], r["steps"], r["state_ratio"], r["pressure_ratio"])
    end
end

main(ARGS)

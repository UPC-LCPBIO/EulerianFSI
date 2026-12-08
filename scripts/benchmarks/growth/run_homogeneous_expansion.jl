# Homogeneous expansion of a material filling the x-periodic channel.
#
#   julia --project=scripts/benchmarks/growth scripts/benchmarks/growth/run_homogeneous_expansion.jl \
#         [--variant=smoke|space|time|stiff|diffusion] [--name=value ...]
#
# from the repository root. Every run writes a manifest (parameters, hash,
# provenance) and a table of errors and step statistics under
# `output_directory/variant`. The variants are described in
# `homogeneous_expansion_variant!`. Observed ratios and orders are computed
# from the measured errors and the actual h or dt; no rate is assumed.

include(joinpath(@__DIR__, "src", "GrowthBenchmarks.jl"))
using .GrowthBenchmarks
using EulerianFSI
using Printf

function variant_from(args)
    for a in args
        startswith(a, "--variant=") && return String(split(a, "=", limit=2)[2])
    end
    return "smoke"
end

_observed(e, h) = [NaN; [log(e[k - 1] / e[k]) / log(h[k - 1] / h[k]) for k in 2:length(e)]]
_ratio(e) = [NaN; [e[k - 1] / e[k] for k in 2:length(e)]]

const STATS_COLUMNS = ["theta_min", "theta_max", "dt_lambda_max", "phase_defect", "complement_defect",
                       "mixture_defect", "resource_defect", "phi_min", "phi_max", "resource_min",
                       "constraint", "log_tensor_max"]

function run_expansion(p, ref, directory)
    variant = p["variant"]
    grids = Int.(p["grids"])
    step_counts = Int.(p["step_counts"])
    against_reference = variant == "time"
    error_columns = against_reference ?
        ["phi", "psi", "resource", "U", "V", "pressure", "state"] :
        ["phi", "resource", "U", "V", "psi", "sigma_yy", "pressure", "total_resource", "state"]
    columns = vcat(["N", "steps", "dt", "status", "rejections", "wall_seconds"], error_columns,
                   ["state_ratio", "state_order", "pressure_ratio", "pressure_order"], STATS_COLUMNS,
                   against_reference ? ["reference_substeps", "reference_change"] : String[])
    table = CSVTable(joinpath(directory, "errors.csv"), columns)
    rows = []
    for N in grids
        reference_state = nothing
        reference_change = NaN
        if against_reference
            sim0, _ = build_homogeneous_expansion(p, ref; N=N, steps=step_counts[1])
            z0 = semidiscrete_state(sim0)
            nsub = p["reference_substeps"]
            reference_state = semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=nsub)
            coarse = semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=nsub ÷ 2)
            reference_change = maximum(maximum(abs, getfield(reference_state, f) .- getfield(coarse, f))
                                       for f in fieldnames(SemidiscreteState))
            @printf("N = %d: semi-discrete reference with %d substeps, change against %d: %.3e\n",
                    N, nsub, nsub ÷ 2, reference_change)
        end
        for steps in step_counts
            sim, init = build_homogeneous_expansion(p, ref; N=N, steps=steps)
            result = run_fixed_steps!(sim, p["T"])
            errors = if result.status !== :completed
                NamedTuple{Tuple(Symbol.(error_columns))}(ntuple(_ -> NaN, length(error_columns)))
            elseif against_reference
                semidiscrete_errors(sim, reference_state)
            else
                homogeneous_expansion_errors(sim, ref, p)
            end
            row = Dict{String,Any}("N" => N, "steps" => steps, "dt" => p["T"] / steps,
                                   "status" => String(result.status), "rejections" => result.rejections,
                                   "wall_seconds" => result.wall_seconds,
                                   "reference_substeps" => p["reference_substeps"], "reference_change" => reference_change)
            for c in error_columns
                row[c] = getfield(errors, Symbol(c))
            end
            for c in STATS_COLUMNS
                row[c] = result.stats[c]
            end
            push!(rows, row)
            @printf("N = %3d  steps = %4d  %-9s  state = %.3e  pressure = %.3e  theta in [%.3f, %.3f]  max dt lambda = %.2f\n",
                    N, steps, result.status, row["state"], row["pressure"], row["theta_min"], row["theta_max"],
                    row["dt_lambda_max"])
            isempty(result.message) || println("    ", result.message)
        end
    end
    # Observed ratios along the refinement direction of the variant.
    h = [length(grids) > 1 ? 1 / r["N"] : r["dt"] for r in rows]
    for key in ("state", "pressure")
        e = [r[key] for r in rows]
        ratio, order = _ratio(e), _observed(e, h)
        for (k, r) in enumerate(rows)
            r["$(key)_ratio"] = ratio[k]
            r["$(key)_order"] = order[k]
        end
    end
    for r in rows
        write_row!(table, r)
    end
    close_table!(table)
    for r in rows
        @printf("  N = %3d  steps = %4d  state ratio %.3f (order %.2f)  pressure ratio %.3f (order %.2f)\n",
                r["N"], r["steps"], r["state_ratio"], r["state_order"], r["pressure_ratio"], r["pressure_order"])
    end
    return rows
end

function run_diffusion(p, directory)
    columns = ["Pe", "N", "steps", "T", "status", "resource_max", "resource_l2", "velocity_max", "phi",
               "theta_min", "theta_max", "dt_lambda_max", "resource_min", "resource_defect"]
    table = CSVTable(joinpath(directory, "errors.csv"), columns)
    for Pe in p["Pe_values"], N in Int.(p["grids"]), steps in Int.(p["step_counts"])
        T = p["diffusion_T"]
        sim, _ = build_diffusion_control(p; N=N, steps=steps, Pe=Pe, T=T)
        result = run_fixed_steps!(sim, T)
        e = diffusion_control_errors(sim, Pe)
        row = Dict{String,Any}("Pe" => Pe, "N" => N, "steps" => steps, "T" => T, "status" => String(result.status),
                               "resource_max" => e.resource_max, "resource_l2" => e.resource_l2,
                               "velocity_max" => e.velocity_max, "phi" => e.phi)
        for c in ("theta_min", "theta_max", "dt_lambda_max", "resource_min", "resource_defect")
            row[c] = result.stats[c]
        end
        write_row!(table, row)
        @printf("Pe = %-5g N = %3d  steps = %3d  %-9s  max error %.3e  L2 %.3e  theta in [%.3f, %.3f]  min c %.4f\n",
                Pe, N, steps, result.status, e.resource_max, e.resource_l2, row["theta_min"], row["theta_max"],
                row["resource_min"])
    end
    close_table!(table)
end

function main(args)
    p = homogeneous_expansion_parameters()
    homogeneous_expansion_variant!(p, variant_from(args))
    apply_overrides!(p, args)
    directory = joinpath(repository_root(), p["output_directory"], p["variant"])
    mkpath(directory)
    if p["variant"] == "diffusion"
        write_run_manifest(joinpath(directory, "manifest.toml"), p)
        run_diffusion(p, directory)
        return
    end
    ref = homogeneous_expansion_reference(Da_g=p["Da_g"], Da_c=p["Da_c"], K_G=p["K_G"], K_C=p["K_C"],
                                          c0=p["c0"], T=p["T"], tolerance=p["reference_tolerance"])
    @printf("Reference: %d RK4 steps in BigFloat, refinement change %.2e, closed-form identity defect %.2e\n",
            ref.steps, ref.refinement_change, ref.identity_defect)
    write_run_manifest(joinpath(directory, "manifest.toml"), p; extra=Dict(
        "reference" => Dict("rk4_steps" => ref.steps, "refinement_change" => ref.refinement_change,
                            "identity_defect" => ref.identity_defect),
    ))
    run_expansion(p, ref, directory)
end

main(ARGS)
